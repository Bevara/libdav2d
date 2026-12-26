/*
 *			GPAC - Multimedia Framework C SDK
 *
 *  This file is part of GPAC / AV2 video decoder filter
 *  based on dav2d (https://code.videolan.org/videolan/dav2d)
 *
 *  Two inputs:
 *  - the track of an MP4 file, one temporal unit per packet, as isobmff gives
 *    it. GPAC has no GF_CODECID for AV2: the identifier is shared by value
 *    with isobmff/av2.h.
 *  - a whole file in the AV2 low-overhead bitstream format (".obu"), which
 *    this filter splits into temporal units itself.
 *
 *  For a whole file, the output pid is deliberately NOT created in
 *  configure_pid: nothing is known about the picture before the data is read,
 *  and a raw video pid declared without width, height and pixel format gives
 *  the resolver no route to an encoder (it links straight to the muxer and
 *  writes uncompressed video instead). The pid is declared from process(),
 *  once the sequence header has been parsed and the geometry is known for
 *  real. A track gives all of it in advance.
 */

#include <gpac/filters.h>
#include <gpac/constants.h>
#include <string.h>
#include <pthread.h>

#include <dav2d/dav2d.h>

/*dav2d sizes its worker stacks through pthread_attr_setstacksize. With
n_threads = 1 no thread is ever created, but the call site survives the link
and the symbol is exported by neither solver - and a side module with an
unresolved import does not instantiate at all, so the filter would simply never
register. Defined here rather than added to the solver export list, which would
mean rebuilding the solver for a call that never runs.*/
int pthread_attr_setstacksize(pthread_attr_t *attr, size_t stacksize)
{
	(void)attr;
	(void)stacksize;
	return 0;
}

/*also missing from the solvers. Nothing can hold the lock in a side module,
which has a single thread, so taking it always succeeds.*/
int pthread_mutex_trylock(pthread_mutex_t *mutex)
{
	return pthread_mutex_lock(mutex);
}

/*a raw OBU stream carries no timestamp, but its content interpretation OBU may
give the frame rate. Without it, 25 fps is what dav2d's own CLI assumes when it
writes y4m from a section-5 file, and the page has no way to pass another value
as a filter option.*/
#define AV2DEC_DEFAULT_FPS	25

#define AV2_CODECID	GF_4CC('A','V','2',' ')

/*input packets kept until their picture comes out. The format has 16 reference
pictures at most, beyond which a picture will not come*/
#define AV2DEC_MAX_PENDING	64

typedef struct
{
	GF_FilterPid *ipid, *opid;

	Dav2dContext *decoder;

	u32 width, height, pix_fmt;
	/*the frame rate is timescale / frame_dur*/
	u32 timescale, frame_dur;
	u64 next_cts;
	Bool is_playing;

	/*track of a file, and not a whole file*/
	Bool framed;
	/*units of the av2C box, each after its size. NULL if the samples hold
	everything (au02)*/
	u8 *config;
	u32 config_size;
	/*the next temporal unit must be given these units*/
	Bool send_config;
	/*references to the properties of the packets being decoded*/
	GF_FilterPacket *pending[AV2DEC_MAX_PENDING];
	u32 nb_pending;
	u8 *tu;
	u32 tu_alloc;
} GF_AV2DecCtx;

/*reads a leb128 as used by the low-overhead bitstream format. Returns the
number of bytes consumed, or 0 if the value does not fit in what is left.*/
static u32 av2dec_leb128(const u8 *data, u32 size, u64 *value)
{
	u32 i;
	*value = 0;
	for (i = 0; i < 8; i++)
	{
		if (i >= size) return 0;
		*value |= ((u64)(data[i] & 0x7f)) << (i * 7);
		if (!(data[i] & 0x80)) return i + 1;
	}
	return 0;
}

/*returns the size in bytes of the temporal unit starting at data, i.e. the run
of OBUs up to (but excluding) the next temporal delimiter - the split dav2d
expects on its input, and the one tools/input/section5.c performs.*/
static u32 av2dec_temporal_unit_size(const u8 *data, u32 size)
{
	u32 pos = 0;
	Bool first = GF_TRUE;

	while (pos < size)
	{
		u64 obu_size;
		u32 len_bytes, obu_type;

		len_bytes = av2dec_leb128(data + pos, size - pos, &obu_size);
		if (!len_bytes) break;
		if (pos + len_bytes + obu_size > size) break;
		if (!obu_size) break;

		obu_type = (data[pos + len_bytes] >> 2) & 0x1f;

		if (first)
		{
			/*a temporal unit must open on a temporal delimiter; if it does not
			the stream is not in the expected format and there is nothing
			sensible to cut on*/
			if (obu_type != DAV2D_OBU_TD) return 0;
			first = GF_FALSE;
		}
		else if (obu_type == DAV2D_OBU_TD)
		{
			break;
		}
		pos += len_bytes + (u32)obu_size;
	}
	return pos;
}

static u32 av2dec_get_pixel_format(int layout, int bpc)
{
	Bool is_10b = (bpc > 8) ? GF_TRUE : GF_FALSE;
	switch (layout)
	{
	case DAV2D_PIXEL_LAYOUT_I420:
		return is_10b ? GF_PIXEL_YUV_10 : GF_PIXEL_YUV;
	case DAV2D_PIXEL_LAYOUT_I422:
		return is_10b ? GF_PIXEL_YUV422_10 : GF_PIXEL_YUV422;
	case DAV2D_PIXEL_LAYOUT_I444:
		return is_10b ? GF_PIXEL_YUV444_10 : GF_PIXEL_YUV444;
	default:
		/*I400 is monochrome: a greyscale pid has no adaptation path in this
		build, so it is refused rather than sent down a chain that cannot
		carry it*/
		return 0;
	}
}

static void av2dec_forget_pending(GF_AV2DecCtx *ctx)
{
	while (ctx->nb_pending)
		gf_filter_pck_unref(ctx->pending[--ctx->nb_pending]);
}

/*start again from nothing: seek, or end of the input*/
static void av2dec_reset(GF_AV2DecCtx *ctx)
{
	if (ctx->decoder) dav2d_flush(ctx->decoder);
	av2dec_forget_pending(ctx);
	ctx->send_config = GF_TRUE;
}

/*input is a track: everything about the output is known from its properties and
from the sequence header of its configuration*/
static GF_Err av2dec_configure_track(GF_AV2DecCtx *ctx, GF_Filter *filter, GF_FilterPid *pid)
{
	const GF_PropertyValue *p;
	u32 pix_fmt = GF_PIXEL_YUV, bytes = 1;

	if (ctx->config) gf_free(ctx->config);
	ctx->config = NULL;
	ctx->config_size = 0;

	/*av2C: version, number of units minus one, then the units. isobmff has
	checked their sizes*/
	p = gf_filter_pid_get_property(pid, GF_PROP_PID_DECODER_CONFIG);
	if (p && p->value.data.ptr && (p->value.data.size > 2))
	{
		Dav2dSequenceHeader seq;

		ctx->config_size = p->value.data.size - 2;
		ctx->config = gf_malloc(ctx->config_size);
		if (!ctx->config) return GF_OUT_OF_MEM;
		memcpy(ctx->config, p->value.data.ptr + 2, ctx->config_size);

		memset(&seq, 0, sizeof(seq));
		if (dav2d_parse_sequence_header(&seq, ctx->config, ctx->config_size) == 0)
		{
			pix_fmt = av2dec_get_pixel_format(seq.layout, 8 + 2 * seq.hbd);
			if (!pix_fmt)
			{
				GF_LOG(GF_LOG_ERROR, GF_LOG_CODEC, ("[AV2Dec] Unsupported output format (layout %d, %d bpc)\n", seq.layout, 8 + 2 * seq.hbd));
				return GF_NOT_SUPPORTED;
			}
			if (seq.hbd) bytes = 2;
		}
	}
	ctx->send_config = GF_TRUE;

	if (!ctx->opid)
	{
		ctx->opid = gf_filter_pid_new(filter);
		if (!ctx->opid) return GF_OUT_OF_MEM;
	}
	gf_filter_pid_copy_properties(ctx->opid, pid);
	gf_filter_pid_set_property(ctx->opid, GF_PROP_PID_CODECID, &PROP_UINT(GF_CODECID_RAW));
	gf_filter_pid_set_property(ctx->opid, GF_PROP_PID_DECODER_CONFIG, NULL);
	gf_filter_pid_set_property(ctx->opid, GF_PROP_PID_PIXFMT, &PROP_UINT(pix_fmt));
	p = gf_filter_pid_get_property(pid, GF_PROP_PID_WIDTH);
	if (p) gf_filter_pid_set_property(ctx->opid, GF_PROP_PID_STRIDE, &PROP_UINT(p->value.uint * bytes));
	/*the first picture confirms the geometry*/
	ctx->width = ctx->height = ctx->pix_fmt = 0;
	return GF_OK;
}

static GF_Err av2dec_configure_pid(GF_Filter *filter, GF_FilterPid *pid, Bool is_remove)
{
	const GF_PropertyValue *p;
	GF_AV2DecCtx *ctx = (GF_AV2DecCtx *)gf_filter_get_udta(filter);

	if (is_remove)
	{
		av2dec_forget_pending(ctx);
		if (ctx->opid)
		{
			gf_filter_pid_remove(ctx->opid);
			ctx->opid = NULL;
		}
		ctx->ipid = NULL;
		return GF_OK;
	}
	if (!gf_filter_pid_check_caps(pid))
		return GF_NOT_SUPPORTED;

	ctx->ipid = pid;
	p = gf_filter_pid_get_property(pid, GF_PROP_PID_STREAM_TYPE);
	ctx->framed = (p && (p->value.uint == GF_STREAM_VISUAL)) ? GF_TRUE : GF_FALSE;
	if (ctx->framed)
		return av2dec_configure_track(ctx, filter, pid);

	/*the whole file in one packet: process() reads it at once*/
	gf_filter_pid_set_framing_mode(pid, GF_TRUE);
	/*the output pid is declared from process(), see the note at the top*/
	return GF_OK;
}

static Bool av2dec_process_event(GF_Filter *filter, const GF_FilterEvent *evt)
{
	GF_AV2DecCtx *ctx = (GF_AV2DecCtx *)gf_filter_get_udta(filter);
	switch (evt->base.type)
	{
	case GF_FEVT_PLAY:
		ctx->is_playing = GF_TRUE;
		if (ctx->framed) av2dec_reset(ctx);
		return GF_FALSE;
	case GF_FEVT_STOP:
		ctx->is_playing = GF_FALSE;
		if (ctx->framed) av2dec_reset(ctx);
		return GF_FALSE;
	default:
		return GF_FALSE;
	}
}

/*reads the frame rate of the stream, once, on its first picture: the timescale
of the output pid cannot change afterwards*/
static void av2dec_read_timing(GF_AV2DecCtx *ctx, const Dav2dPicture *pic)
{
	const Dav2dContentInterpretation *ci = pic->ci;

	ctx->timescale = AV2DEC_DEFAULT_FPS;
	ctx->frame_dur = 1;
	if (ci && ci->timing_info_present && ci->timing.time_scale && ci->timing.num_units_in_display_tick)
	{
		u64 dur = ci->timing.num_units_in_display_tick;
		if (ci->timing.equal_elemental_interval && ci->timing.num_ticks_per_elemental_duration)
			dur *= ci->timing.num_ticks_per_elemental_duration;
		/*anything outside 1 to 240 fps is taken as a wrong header*/
		if ((dur <= ci->timing.time_scale) && (dur * 240 >= ci->timing.time_scale))
		{
			ctx->timescale = ci->timing.time_scale;
			ctx->frame_dur = (u32)dur;
		}
	}
}

/*declares the output pid with the real geometry, or updates it if the sequence
changes mid-stream*/
static GF_Err av2dec_declare_output(GF_AV2DecCtx *ctx, GF_Filter *filter, const Dav2dPicture *pic)
{
	u32 pix_fmt = av2dec_get_pixel_format(pic->p.layout, pic->p.bpc);
	u32 stride;

	if (!pix_fmt)
	{
		GF_LOG(GF_LOG_ERROR, GF_LOG_CODEC, ("[AV2Dec] Unsupported output format (layout %d, %d bpc)\n", pic->p.layout, pic->p.bpc));
		return GF_NOT_SUPPORTED;
	}
	stride = pic->p.w * ((pic->p.bpc > 8) ? 2 : 1);

	if (!ctx->opid)
	{
		av2dec_read_timing(ctx, pic);
		ctx->opid = gf_filter_pid_new(filter);
		if (!ctx->opid) return GF_OUT_OF_MEM;
		gf_filter_pid_copy_properties(ctx->opid, ctx->ipid);
		gf_filter_pid_set_property(ctx->opid, GF_PROP_PID_STREAM_TYPE, &PROP_UINT(GF_STREAM_VISUAL));
		gf_filter_pid_set_property(ctx->opid, GF_PROP_PID_CODECID, &PROP_UINT(GF_CODECID_RAW));
		gf_filter_pid_set_property(ctx->opid, GF_PROP_PID_TIMESCALE, &PROP_UINT(ctx->timescale));
		gf_filter_pid_set_property(ctx->opid, GF_PROP_PID_FPS, &PROP_FRAC_INT(ctx->timescale, ctx->frame_dur));
	}

	if ((ctx->width != (u32)pic->p.w) || (ctx->height != (u32)pic->p.h) || (ctx->pix_fmt != pix_fmt))
	{
		ctx->width = pic->p.w;
		ctx->height = pic->p.h;
		ctx->pix_fmt = pix_fmt;
		gf_filter_pid_set_property(ctx->opid, GF_PROP_PID_WIDTH, &PROP_UINT(ctx->width));
		gf_filter_pid_set_property(ctx->opid, GF_PROP_PID_HEIGHT, &PROP_UINT(ctx->height));
		gf_filter_pid_set_property(ctx->opid, GF_PROP_PID_STRIDE, &PROP_UINT(stride));
		gf_filter_pid_set_property(ctx->opid, GF_PROP_PID_PIXFMT, &PROP_UINT(pix_fmt));
	}
	return GF_OK;
}

static void av2dec_send_picture(GF_AV2DecCtx *ctx, const Dav2dPicture *pic)
{
	GF_FilterPacket *dst_pck;
	u8 *output;
	u32 i, y, out_size, nb_planes;
	u32 bytes_per_sample = (pic->p.bpc > 8) ? 2 : 1;
	u32 cw, ch;

	switch (pic->p.layout)
	{
	case DAV2D_PIXEL_LAYOUT_I420: cw = (pic->p.w + 1) / 2; ch = (pic->p.h + 1) / 2; nb_planes = 3; break;
	case DAV2D_PIXEL_LAYOUT_I422: cw = (pic->p.w + 1) / 2; ch = pic->p.h;           nb_planes = 3; break;
	case DAV2D_PIXEL_LAYOUT_I444: cw = pic->p.w;           ch = pic->p.h;           nb_planes = 3; break;
	default: return;
	}

	out_size = (pic->p.w * pic->p.h + 2 * cw * ch) * bytes_per_sample;

	dst_pck = gf_filter_pck_new_alloc(ctx->opid, out_size, &output);
	if (!dst_pck) return;

	/*gpac expects the planes packed one after the other with no padding, so
	they are copied row by row, dropping dav2d's own stride*/
	for (i = 0; i < nb_planes; i++)
	{
		u32 pw = i ? cw : (u32)pic->p.w;
		u32 ph = i ? ch : (u32)pic->p.h;
		u32 row_size = pw * bytes_per_sample;
		ptrdiff_t stride = pic->stride[i ? 1 : 0];
		const u8 *plane = (const u8 *)pic->data[i];

		for (y = 0; y < ph; y++)
		{
			memcpy(output, plane + (size_t)y * stride, row_size);
			output += row_size;
		}
	}

	if (ctx->framed)
	{
		/*the pictures come out in the order of display, not in that of the
		packets: each one carries the time of its own*/
		for (i = 0; i < ctx->nb_pending; i++)
		{
			if (gf_filter_pck_get_cts(ctx->pending[i]) != (u64)pic->m.timestamp) continue;
			gf_filter_pck_merge_properties(ctx->pending[i], dst_pck);
			gf_filter_pck_unref(ctx->pending[i]);
			ctx->nb_pending--;
			memmove(&ctx->pending[i], &ctx->pending[i + 1], (ctx->nb_pending - i) * sizeof(ctx->pending[0]));
			break;
		}
		gf_filter_pck_set_cts(dst_pck, (u64)pic->m.timestamp);
		gf_filter_pck_set_dts(dst_pck, (u64)pic->m.timestamp);
		gf_filter_pck_set_sap(dst_pck, GF_FILTER_SAP_1);
		gf_filter_pck_send(dst_pck);
		return;
	}

	gf_filter_pck_set_cts(dst_pck, ctx->next_cts);
	gf_filter_pck_set_duration(dst_pck, ctx->frame_dur);
	gf_filter_pck_set_sap(dst_pck, GF_FILTER_SAP_1);
	gf_filter_pck_send(dst_pck);

	ctx->next_cts += ctx->frame_dur;
}

/*drains every picture dav2d is holding. DAV2D_ERR(EAGAIN) means "no picture
yet", anything else negative is a real failure.*/
static GF_Err av2dec_drain(GF_AV2DecCtx *ctx, GF_Filter *filter)
{
	for (;;)
	{
		Dav2dPicture pic;
		int res;

		memset(&pic, 0, sizeof(pic));
		res = dav2d_get_picture(ctx->decoder, &pic);
		if ((res == DAV2D_ERR(EAGAIN)) || (res == DAV2D_EOF)) return GF_OK;
		if (res < 0)
		{
			GF_LOG(GF_LOG_WARNING, GF_LOG_CODEC, ("[AV2Dec] dav2d_get_picture failed (%d)\n", res));
			return GF_OK;
		}

		if (av2dec_declare_output(ctx, filter, &pic) == GF_OK)
			av2dec_send_picture(ctx, &pic);

		dav2d_picture_unref(&pic);
	}
}

/*gives one temporal unit to the decoder, and sends the pictures it frees*/
static GF_Err av2dec_decode(GF_AV2DecCtx *ctx, GF_Filter *filter, const u8 *data, u32 size, s64 timestamp)
{
	Dav2dData in;
	u8 *buf;

	memset(&in, 0, sizeof(in));
	buf = dav2d_data_create(&in, size);
	if (!buf) return GF_OUT_OF_MEM;
	memcpy(buf, data, size);
	in.m.timestamp = timestamp;

	/*dav2d_send_data consumes the buffer progressively: it may take only
	part of it and ask to be called again once pictures have been pulled
	out*/
	while (in.sz)
	{
		int res = dav2d_send_data(ctx->decoder, &in);
		if (res < 0 && res != DAV2D_ERR(EAGAIN))
		{
			GF_LOG(GF_LOG_WARNING, GF_LOG_CODEC, ("[AV2Dec] dav2d_send_data failed (%d)\n", res));
			dav2d_data_unref(&in);
			break;
		}
		av2dec_drain(ctx, filter);
	}
	return av2dec_drain(ctx, filter);
}

/*no more input is coming: pull out the pictures still held for reordering, then
get ready for another start*/
static void av2dec_end(GF_AV2DecCtx *ctx, GF_Filter *filter)
{
	dav2d_send_data(ctx->decoder, NULL);
	av2dec_drain(ctx, filter);
	av2dec_reset(ctx);
}

/*units that av2C may hold. Those of a sample are then copies, that the
specification says to discard*/
static Bool av2dec_is_config_obu(const u8 *obu, u32 size)
{
	u32 hdr_size = (obu[0] & 0x80) ? 2 : 1;

	switch ((obu[0] >> 2) & 0x1f)
	{
	case DAV2D_OBU_SEQ_HDR:
	case DAV2D_OBU_LAYER_CFG_REC:
	case DAV2D_OBU_ATLAS_SEG:
	case DAV2D_OBU_OP_PT_SET:
	case DAV2D_OBU_MSDO:
		return GF_TRUE;
	case DAV2D_OBU_METADATA:
	case DAV2D_OBU_METADATA_GRP:
		/*those of all layers (31) that come before the picture: the first bit
		after the header is metadata_is_suffix*/
		if ((hdr_size != 2) || (size < 3)) return GF_FALSE;
		return (((obu[1] & 0x1f) == 31) && !(obu[2] & 0x80)) ? GF_TRUE : GF_FALSE;
	default:
		return GF_FALSE;
	}
}

/*builds the temporal unit of a sample: a temporal delimiter, the units of av2C,
then those of the sample. av2C is only needed where decoding may start*/
static u32 av2dec_build_tu(GF_AV2DecCtx *ctx, const u8 *data, u32 size, Bool is_sap)
{
	u32 pos = 0, out, max_size = 2 + ctx->config_size + size;

	if (ctx->tu_alloc < max_size)
	{
		u8 *tu = gf_realloc(ctx->tu, max_size);
		if (!tu) return 0;
		ctx->tu = tu;
		ctx->tu_alloc = max_size;
	}
	ctx->tu[0] = 1;
	ctx->tu[1] = DAV2D_OBU_TD << 2;
	out = 2;
	if (ctx->config && (is_sap || ctx->send_config))
	{
		memcpy(ctx->tu + out, ctx->config, ctx->config_size);
		out += ctx->config_size;
	}
	ctx->send_config = GF_FALSE;

	while (pos < size)
	{
		u64 obu_size;
		u32 len_bytes = av2dec_leb128(data + pos, size - pos, &obu_size);

		if (!len_bytes || !obu_size || (obu_size > size - pos - len_bytes))
		{
			GF_LOG(GF_LOG_WARNING, GF_LOG_CODEC, ("[AV2Dec] Corrupted sample, %u bytes ignored\n", size - pos));
			break;
		}
		if (!ctx->config || !av2dec_is_config_obu(data + pos + len_bytes, (u32)obu_size))
		{
			memcpy(ctx->tu + out, data + pos, len_bytes + (u32)obu_size);
			out += len_bytes + (u32)obu_size;
		}
		pos += len_bytes + (u32)obu_size;
	}
	return out;
}

static GF_Err av2dec_process_track(GF_AV2DecCtx *ctx, GF_Filter *filter)
{
	GF_FilterPacket *pck;
	const u8 *data;
	u32 size, tu_size;
	u64 cts;
	GF_Err e = GF_OK;

	pck = gf_filter_pid_get_packet(ctx->ipid);
	if (!pck)
	{
		if (gf_filter_pid_is_eos(ctx->ipid))
		{
			av2dec_end(ctx, filter);
			gf_filter_pid_set_eos(ctx->opid);
			return GF_EOS;
		}
		return GF_OK;
	}

	data = gf_filter_pck_get_data(pck, &size);
	if (!data || !size)
	{
		gf_filter_pid_drop_packet(ctx->ipid);
		return data ? GF_OK : GF_IO_ERR;
	}
	cts = gf_filter_pck_get_cts(pck);

	if (ctx->nb_pending == AV2DEC_MAX_PENDING)
	{
		gf_filter_pck_unref(ctx->pending[0]);
		ctx->nb_pending--;
		memmove(&ctx->pending[0], &ctx->pending[1], ctx->nb_pending * sizeof(ctx->pending[0]));
	}
	if (gf_filter_pck_ref_props(&pck) == GF_OK)
		ctx->pending[ctx->nb_pending++] = pck;

	tu_size = av2dec_build_tu(ctx, data, size, gf_filter_pck_get_sap(gf_filter_pid_get_packet(ctx->ipid)) ? GF_TRUE : GF_FALSE);
	if (tu_size)
		e = av2dec_decode(ctx, filter, ctx->tu, tu_size, (s64)cts);
	else
		e = GF_OUT_OF_MEM;

	gf_filter_pid_drop_packet(ctx->ipid);
	return e;
}

static GF_Err av2dec_process(GF_Filter *filter)
{
	GF_FilterPacket *pck;
	const u8 *data;
	u32 size, pos;
	GF_AV2DecCtx *ctx = (GF_AV2DecCtx *)gf_filter_get_udta(filter);

	if (ctx->framed)
		return av2dec_process_track(ctx, filter);

	pck = gf_filter_pid_get_packet(ctx->ipid);
	if (!pck)
	{
		if (gf_filter_pid_is_eos(ctx->ipid))
		{
			if (ctx->opid) gf_filter_pid_set_eos(ctx->opid);
			return GF_EOS;
		}
		return GF_OK;
	}

	data = gf_filter_pck_get_data(pck, &size);
	if (!data)
	{
		gf_filter_pid_drop_packet(ctx->ipid);
		return GF_IO_ERR;
	}

	/*whole-file input: the elementary stream arrives as one packet, which is
	walked here one temporal unit at a time*/
	pos = 0;
	while (pos < size)
	{
		u32 tu_size = av2dec_temporal_unit_size(data + pos, size - pos);

		if (!tu_size)
		{
			GF_LOG(GF_LOG_ERROR, GF_LOG_CODEC, ("[AV2Dec] Not an AV2 low-overhead bitstream (no temporal delimiter at offset %u)\n", pos));
			break;
		}
		if (av2dec_decode(ctx, filter, data + pos, tu_size, 0) == GF_OUT_OF_MEM)
		{
			gf_filter_pid_drop_packet(ctx->ipid);
			return GF_OUT_OF_MEM;
		}
		pos += tu_size;
	}
	av2dec_end(ctx, filter);

	gf_filter_pid_drop_packet(ctx->ipid);

	if (ctx->opid) gf_filter_pid_set_eos(ctx->opid);
	return GF_EOS;
}

static GF_Err av2dec_initialize(GF_Filter *filter)
{
	GF_AV2DecCtx *ctx = (GF_AV2DecCtx *)gf_filter_get_udta(filter);
	Dav2dSettings s;
	int res;

	dav2d_default_settings(&s);
	/*side modules are single-threaded: dav2d only spawns workers when
	n_threads resolves to more than one, so pinning it to 1 keeps the whole
	decode in the calling thread. Left at its default (0 = auto) it would size
	the pool from the CPU count and queue work no one ever runs.*/
	s.n_threads = 1;
	s.max_frame_delay = 1;

	res = dav2d_open(&ctx->decoder, &s);
	if (res < 0)
	{
		GF_LOG(GF_LOG_ERROR, GF_LOG_CODEC, ("[AV2Dec] dav2d_open failed (%d)\n", res));
		return GF_NOT_SUPPORTED;
	}
	return GF_OK;
}

static void av2dec_finalize(GF_Filter *filter)
{
	GF_AV2DecCtx *ctx = (GF_AV2DecCtx *)gf_filter_get_udta(filter);
	if (ctx->decoder)
	{
		dav2d_close(&ctx->decoder);
		ctx->decoder = NULL;
	}
	av2dec_forget_pending(ctx);
	if (ctx->config) gf_free(ctx->config);
	if (ctx->tu) gf_free(ctx->tu);
}

static const GF_FilterCapability AV2DecCaps[] =
	{
		CAP_UINT(GF_CAPS_INPUT, GF_PROP_PID_STREAM_TYPE, GF_STREAM_FILE),
		CAP_STRING(GF_CAPS_INPUT, GF_PROP_PID_FILE_EXT, "obu|av2"),
		CAP_STRING(GF_CAPS_INPUT, GF_PROP_PID_MIME, "video/AV2|video/x-av2|video/obu"),
		CAP_UINT(GF_CAPS_OUTPUT, GF_PROP_PID_STREAM_TYPE, GF_STREAM_VISUAL),
		CAP_UINT(GF_CAPS_OUTPUT, GF_PROP_PID_CODECID, GF_CODECID_RAW),
		{0},
		CAP_UINT(GF_CAPS_INPUT, GF_PROP_PID_STREAM_TYPE, GF_STREAM_VISUAL),
		CAP_UINT(GF_CAPS_INPUT, GF_PROP_PID_CODECID, AV2_CODECID),
		CAP_BOOL(GF_CAPS_INPUT_EXCLUDED, GF_PROP_PID_UNFRAMED, GF_TRUE),
		CAP_UINT(GF_CAPS_OUTPUT, GF_PROP_PID_STREAM_TYPE, GF_STREAM_VISUAL),
		CAP_UINT(GF_CAPS_OUTPUT, GF_PROP_PID_CODECID, GF_CODECID_RAW),
};

GF_FilterRegister AV2DecoderRegister = {
	.name = "av2dec",
	GF_FS_SET_DESCRIPTION("AV2 video decoder")
		GF_FS_SET_HELP("This filter decodes AV2 video, from a track or from an elementary stream (low-overhead bitstream format, .obu), using dav2d.")
			.private_size = sizeof(GF_AV2DecCtx),
	SETCAPS(AV2DecCaps),
	.initialize = av2dec_initialize,
	.configure_pid = av2dec_configure_pid,
	.process = av2dec_process,
	.process_event = av2dec_process_event,
	.finalize = av2dec_finalize,
};

const GF_FilterRegister * EMSCRIPTEN_KEEPALIVE av2dec_register(GF_FilterSession *session)
{
	return &AV2DecoderRegister;
}

/*Bevara: side modules register their own filters at load time.*/
#include "filter_register.h"
__attribute__((constructor))
void register_av2dec(void) {
    gf_filter_auto_register("av2dec", av2dec_register);
}
