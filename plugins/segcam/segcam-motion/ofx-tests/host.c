/* Use the Preview host's suites, against the official OpenFX headers. */
#ifndef _WIN32
/* nanosleep, which -std=c11 hides on glibc without it. */
#define _POSIX_C_SOURCE 200809L
#endif
#define main preview_main
#include "../../../../vfx-core/wrappers/ofx/minihost/minihost.c"
#include <time.h>
#include "ofxMessage.h"
#undef main

static Img history[32], output;
static OfxPropertySetHandle history_props[32], output_props;
static int reads;
static OfxHost host;
static int stream(char **argv);
static int stream_cases(void);
/* Resolve turns temporal clip access off, and is the host earlier frames are trusted in. */
static int as_resolve;
/* The plugin keeps what it computed between renders, so it may read frames in any order and
   hold the current frame while it reads another. */
static OfxPropertySetHandle temporal(OfxImageClipHandle c, OfxTime t) {
    if (!strcmp(c->name, "Output")) return output_props;
    CHECK(t >= 0 && t < 32 && t == (int)t, "bad frame time %g", t);
    CHECK(images_out <= 1, "more than two source images held (%d)", images_out + 1);
    reads++;
    return t >= 0 && t < 32 ? history_props[(int)t] : NULL;
}
/* Motion detection with the face parts off from the start, so the face models never load: their
   load holds the D3D12 device lock, and the device would open late by however long it takes. */
static void motion_only(OfxImageEffectHandle e) {
    set_param(e, "detect", 0, 0);
    set_param(e, "eyes", 0, 0);
    set_param(e, "mouth", 0, 0);
}
/* The source clip's alpha, by the number the cases give: straight, premultiplied, opaque. */
static const char *const PREMULTIPLICATION[]={kOfxImageUnPreMultiplied,kOfxImagePreMultiplied,kOfxImageOpaque};
static OfxImageEffectHandle instance(int mode, int premult) {
    OfxImageEffectHandle e = make_instance_with(kOfxImageEffectContextFilter, motion_only);
    set_param(e, "output", mode, 0);
    ClipRec *src = clip_find(e, "Source");
    setDouble(src->props, kOfxImageEffectPropFrameRange, 0, 0);
    setDouble(src->props, kOfxImageEffectPropFrameRange, 1, 31);
    setString(src->props, kOfxImageEffectPropPreMultiplication, 0, PREMULTIPLICATION[premult]);
    if (!as_resolve) {
        CHECK(find(e->props, kOfxImageEffectPropTemporalClipAccess, 0)->i[0] == 1, "effect temporal disabled");
        CHECK(find(src->props, kOfxImageEffectPropTemporalClipAccess, 0)->i[0] == 1, "clip temporal disabled");
    }
    return e;
}
static void render_frame(OfxImageEffectHandle e, int t) {
    OfxPropertySetHandle args=props_new();
    setDouble(args,kOfxPropTime,0,t);
    int window[4]={0,0,320,180}; setIntN(args,kOfxImageEffectPropRenderWindow,4,window);
    reads=0;
    CHECK(action(kOfxImageEffectActionRender,e,args,NULL)==kOfxStatOK,"render failed at %d",t);
    CHECK(images_out==0,"image leak");
}
/* Inverts frames `from` to `to`; a second call changes them back. */
static void edit_frames(int from, int to) {
    for(int t=from;t<=to;t++) {
        unsigned char *data=history[t].data;
        for(size_t i=0;i<(size_t)320*180*4;i++) if(i%4!=3) data[i]^=0xff;
    }
}
/* An open instance keeps its GPU memory, and these cases make thousands. */
static void close_instance(OfxImageEffectHandle e) {
    CHECK(action(kOfxActionDestroyInstance,e,NULL,NULL)==kOfxStatOK,"destroy failed");
}
/* Call after a kept instance's renders: a cold render would stretch the gap a stream needs. */
static int same_as_fresh(int mode, int t, const unsigned char *pixels) {
    OfxImageEffectHandle fresh=instance(mode,0);
    render_frame(fresh,t);
    close_instance(fresh);
    return !memcmp(pixels,output.data,(size_t)320*180*4);
}
/* Waits `ms` milliseconds: before a failed render's retry, or as long as an edit takes at least. */
static void wait_ms(int ms) {
#ifdef _WIN32
    Sleep(ms);
#else
    struct timespec wait={ms/1000,(long)(ms%1000)*1000000L};
    nanosleep(&wait,NULL);
#endif
}
static void begin_sequence(OfxImageEffectHandle e, int first, int last) {
    OfxPropertySetHandle sequence=props_new();
    setDouble(sequence,kOfxImageEffectPropFrameRange,0,first);
    setDouble(sequence,kOfxImageEffectPropFrameRange,1,last);
    CHECK(action(kOfxImageEffectActionBeginSequenceRender,e,sequence,NULL)==kOfxStatOK,"begin sequence failed");
}
/* Longer than the gap in which a render trusts the check before it (MAX_RESUME_GAP). */
#define EDIT_MS 150
/* Export orders seen in Resolve, after an edit. Each frame's last render equals fresh. */
static void replay_order(int mode, const char *name, const int *order, int n, int from, int to) {
    OfxImageEffectHandle e=instance(mode,0);
    for(int t=6;t<=23;t++) render_frame(e,t);
    for(int t=10;t<=13;t++) render_frame(e,t);
    edit_frames(from,to);
    wait_ms(EDIT_MS);
    static unsigned char rendered[16][320*180*4];
    for(int i=0;i<n;i++) {
        int t=order[i];
        begin_sequence(e,t,t);
        render_frame(e,t);
        memcpy(rendered[i],output.data,sizeof rendered[i]);
    }
    for(int i=0;i<n;i++) {
        int t=order[i], again=0;
        for(int j=i+1;j<n;j++) again|=order[j]==t;
        if(!again) CHECK(same_as_fresh(mode,t,rendered[i]),"%s, mode %d, edit %d to %d: frame %d differs from a fresh render",name,mode,from,to,t);
    }
    edit_frames(from,to);
    close_instance(e);
}
/* 1 MB is four of these 320x180 8 bit frames. NULL takes the budget away again. */
#define BUDGET_FRAMES 4
static void set_variable(const char *name, const char *mb) {
#ifdef _WIN32
    _putenv_s(name, mb ? mb : "");
#else
    if (mb) setenv(name, mb, 1); else unsetenv(name);
#endif
}
/* Playback's budget. */
static void set_budget(const char *mb) { set_variable("VFX_OFX_FETCH_BUDGET_MB", mb); }
/* The memory limit of a render that may be exported. */
static void set_start_budget(const char *mb) { set_variable("VFX_OFX_START_BUDGET_MB", mb); }
/* Under a fetch budget a stream stays exact. The budget is for playback only: a held frame after an
   edit and a jump, as an export from an In point, read all they need and equal a fresh render at
   once. The fresh renders go without a budget. */
static void within_budget(int mode) {
    static unsigned char streamed[24][320*180*4];
    OfxImageEffectHandle e=instance(mode,0);
    set_budget("1");
    for(int t=0;t<24;t++) {
        render_frame(e,t);
        CHECK(reads<=BUDGET_FRAMES+1,"mode %d: a stream under a budget read %d frames at %d",mode,reads,t);
        memcpy(streamed[t],output.data,sizeof streamed[t]);
    }
    set_budget(NULL);
    for(int t=0;t<24;t++) CHECK(same_as_fresh(mode,t,streamed[t]),"mode %d: frame %d of a stream under a budget differs from a fresh render",mode,t);

    edit_frames(0,21);
    wait_ms(EDIT_MS);
    set_budget("1");
    render_frame(e,23);
    memcpy(streamed[0],output.data,sizeof streamed[0]);
    set_budget(NULL);
    CHECK(same_as_fresh(mode,23,streamed[0]),"mode %d: a held frame after an edit differs from a fresh render",mode);
    /* Changing the frames back is another edit. A jump to 12 and a stream from there. */
    edit_frames(0,21);
    wait_ms(EDIT_MS);
    set_budget("1");
    for(int t=12;t<24;t++) {
        render_frame(e,t);
        /* A stream fetches the current frame twice: to see the source didn't start over, and to
           draw it. */
        if(t>12) CHECK(reads<=3,"mode %d: a stream after a jump read %d frames at %d",mode,reads,t);
        memcpy(streamed[t],output.data,sizeof streamed[t]);
    }
    set_budget(NULL);
    for(int t=12;t<24;t++) CHECK(same_as_fresh(mode,t,streamed[t]),"mode %d: frame %d of a stream after a jump differs from a fresh render",mode,t);
    close_instance(e);
}
/* Plays to 23, pauses there, edits, then renders `order` as Resolve's export does. Each frame's last
   render, the one an export writes, equals fresh, also under a fetch budget. The first render checks
   earlier frames, and so does a repeat. Any other render straight after one trusts it, and reads
   only frames with nothing kept. */
static void export_is_fresh(int mode, const char *name, const int *order, int n, int from, int to, const char *mb) {
    OfxImageEffectHandle e=instance(mode,0);
    for(int t=0;t<=23;t++) render_frame(e,t);
    render_frame(e,23);
    edit_frames(from,to);
    wait_ms(EDIT_MS);
    static unsigned char rendered[16][320*180*4];
    set_budget(mb);
    for(int i=0;i<n;i++) {
        begin_sequence(e,order[i],order[i]);
        render_frame(e,order[i]);
        if(i>0 && order[i]==order[i-1]+1) CHECK(reads<=3,"%s, mode %d, edit %d to %d: a render after a check read %d frames at %d",name,mode,from,to,reads,order[i]);
        memcpy(rendered[i],output.data,sizeof rendered[i]);
    }
    set_budget(NULL);
    for(int i=0;i<n;i++) {
        int t=order[i], again=0;
        for(int j=i+1;j<n;j++) again|=order[j]==t;
        if(!again) CHECK(same_as_fresh(mode,t,rendered[i]),"%s, mode %d, edit %d to %d, budget %s: frame %d differs from a fresh render",name,mode,from,to,mb?mb:"none",t);
    }
    edit_frames(from,to);
    close_instance(e);
}
/* Past the memory limit an export's first frames have a shorter trail, never an old one: an
   instance that kept frames from before an edit draws what one that kept nothing does. */
static void export_past_limit(int mode, const char *name, const int *order, int n, int from, int to) {
    static unsigned char rendered[2][16][320*180*4];
    for(int kept=0;kept<2;kept++) {
        OfxImageEffectHandle e=instance(mode,0);
        if(kept) {
            for(int t=0;t<=23;t++) render_frame(e,t);
            render_frame(e,23);
        }
        edit_frames(from,to);
        wait_ms(EDIT_MS);
        set_start_budget("1");
        for(int i=0;i<n;i++) {
            begin_sequence(e,order[i],order[i]);
            render_frame(e,order[i]);
            CHECK(reads<=BUDGET_FRAMES+2,"%s, mode %d, edit %d to %d: past the limit a render read %d frames at %d",name,mode,from,to,reads,order[i]);
            memcpy(rendered[kept][i],output.data,sizeof rendered[kept][i]);
        }
        set_start_budget(NULL);
        edit_frames(from,to);
        close_instance(e);
    }
    for(int i=0;i<n;i++) CHECK(!memcmp(rendered[0][i],rendered[1][i],sizeof rendered[0][i]),"%s, mode %d, edit %d to %d: past the limit frame %d shows what was kept",name,mode,from,to,order[i]);
}
static int export_after_edit(void) {
    as_resolve=1;
    setString(host.host,kOfxPropName,0,"DaVinci Resolve");
    for(int t=0;t<32;t++) {
        history[t]=img_new(0,0,320,180,kOfxBitDepthByte);
        for(int y=0;y<180;y++) for(int x=0;x<320;x++) {
            float v=20+t*6<=x && x<60+t*6 && 60<=y && y<105 ? .86f : .09f;
            float *p=at(&history[t],x,y); p[0]=p[1]=p[2]=v; p[3]=1;
        }
        store(&history[t]);
        history_props[t]=image_props(&history[t]);
    }
    output=img_new(0,0,320,180,kOfxBitDepthByte); output_props=image_props(&output);
    temporal_image=temporal;
    static unsigned char streamed[2][320*180*4], sequence[3][320*180*4];
    /* The first two were seen on macOS: the frame at the playhead, then a step back to the range.
       `late_step_back` is from an older note, kept as the harder case. */
    static const int swapped_start[]={23,15,14,16,17,18,19,20,21,22,23,14,14,14};
    static const int forward_start[]={23,14,15,16,17,18,19,20,21,22,23,14,14,14};
    static const int late_step_back[]={14,14,14,16,15,17,18,19,20,21,22,23};
    /* In points around the paused frame, 23. An export and a play from a pause look the same. */
    static const int in_at_pause[]={23,23,24,25,26,27,28};
    static const int in_after_pause[]={23,24,25,26,27,28};
    static const int in_after_pause_alone[]={24,25,26,27,28};
    static const int from_start[]={23,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14};
#define REPLAY(order,from,to) replay_order(mode,#order,order,sizeof order/sizeof *order,from,to)
    for(int m=0;m<2;m++) {
        int mode=m?3:0;
        OfxImageEffectHandle e=instance(mode,0);
        render_frame(e,20); render_frame(e,21);
        edit_frames(0,21);
        render_frame(e,22);
        CHECK(reads==1,"mode %d: a stream read %d frames",mode,reads);
        memcpy(streamed[0],output.data,sizeof streamed[0]);
        render_frame(e,23);
        memcpy(streamed[1],output.data,sizeof streamed[1]);
        CHECK(!same_as_fresh(mode,22,streamed[0]),"mode %d: a stream checked earlier frames",mode);
        edit_frames(0,21);
        close_instance(e);

        e=instance(mode,0);
        render_frame(e,20); render_frame(e,21);
        edit_frames(0,21);
        for(int t=22;t<24;t++) {
            begin_sequence(e,t,t);
            render_frame(e,t);
            CHECK(reads==1,"mode %d: a begin for frame %d alone read %d frames",mode,t,reads);
            CHECK(!memcmp(output.data,streamed[t-22],sizeof streamed[0]),"mode %d: a begin for frame %d alone changed the stream",mode,t);
        }
        edit_frames(0,21);
        close_instance(e);

        e=instance(mode,0);
        render_frame(e,20); render_frame(e,21);
        edit_frames(0,21);
        begin_sequence(e,22,31);
        render_frame(e,22);
        CHECK(reads>1,"mode %d: the first frame of a sequence read %d frames",mode,reads);
        memcpy(sequence[0],output.data,sizeof sequence[0]);
        render_frame(e,23);
        CHECK(reads<=2,"mode %d: the sequence's next frame read %d frames",mode,reads);
        memcpy(sequence[1],output.data,sizeof sequence[1]);
        render_frame(e,24);
        CHECK(reads==1,"mode %d: the frame after read %d frames",mode,reads);
        memcpy(sequence[2],output.data,sizeof sequence[2]);
        CHECK(same_as_fresh(mode,22,sequence[0]),"mode %d: the first frame of a sequence missed the edit",mode);
        CHECK(same_as_fresh(mode,23,sequence[1]),"mode %d: the sequence's next frame differs",mode);
        CHECK(same_as_fresh(mode,24,sequence[2]),"mode %d: the frame after differs",mode);
        edit_frames(0,21);
        close_instance(e);

        REPLAY(swapped_start,0,13);
        REPLAY(swapped_start,15,15);
        REPLAY(forward_start,0,13);
        REPLAY(forward_start,15,15);
        REPLAY(late_step_back,0,13);
        REPLAY(late_step_back,15,15);
        within_budget(mode);
#define EXPORT(order) for(int i=0;i<4;i++) for(int b=0;b<2;b++) export_is_fresh(mode,#order,order,sizeof order/sizeof *order,edits[i][0],edits[i][1],b?"1":NULL)
        static const int edits[][2]={{0,31},{0,13},{15,15},{0,21}};
        EXPORT(swapped_start);
        EXPORT(forward_start);
        EXPORT(in_at_pause);
        EXPORT(in_after_pause);
        EXPORT(in_after_pause_alone);
        EXPORT(from_start);
#define PAST_LIMIT(order) for(int i=0;i<4;i++) export_past_limit(mode,#order,order,sizeof order/sizeof *order,edits[i][0],edits[i][1])
        PAST_LIMIT(forward_start);
        PAST_LIMIT(in_at_pause);
        PAST_LIMIT(in_after_pause);
        PAST_LIMIT(in_after_pause_alone);
    }
    printf("export after edit: %d failures\n",failures);
    return failures?1:0;
}
/* The message suite: how many errors failed renders showed, and the last. */
static char last_error[512];
static int errors_shown;
static OfxStatus record_error(const char *type, const char *format, va_list args) {
    CHECK(!strcmp(type, kOfxMessageError), "message type %s", type);
    vsnprintf(last_error, sizeof last_error, format, args);
    errors_shown++;
    return kOfxStatOK;
}
static OfxStatus message(void *handle, const char *type, const char *id, const char *format, ...) {
    (void)handle; (void)id;
    va_list args; va_start(args, format);
    OfxStatus status = record_error(type, format, args);
    va_end(args);
    return status;
}
static OfxMessageSuiteV1 message_suite = { message };
static const void *fetch_suite(OfxPropertySetHandle host_props, const char *name, int version) {
    if (!strcmp(name, kOfxMessageSuite) && version == 1) return &message_suite;
    return fetchSuite(host_props, name, version);
}
#ifdef _WIN32
#include "quit.h"
#endif
/* argv: plugin input output mode depth top premult order, where order is 0 forwards, 1 backwards,
   2 shuffled, 3 every frame cold on a fresh instance, 4 forwards rendering a failed frame again
   for up to 10 s, as an editor does, and 6 forwards as Resolve's playback that has dropped a
   frame. With VFX_OFX_REMOVE_DEVICE_AFTER set, orders 4 and 6 check that no render failed and no
   error was shown, since the plugin waits for the next device.
   Frames are written in frame order.
   Or argv: plugin export, for export_after_edit. Or the arguments of quit.h. */
int main(int argc, char **argv) {
    if (argc != 9 && argc != 7 && argc != 3) return 2;
    void *lib = open_plugin(argv[1]);
    if (!lib) { open_failed(); return 2; }
    OfxPlugin *(*getp)(int) = plugin_symbol(lib,"OfxGetPlugin");
    plugin = getp(0);
    CHECK(!strcmp(plugin->pluginIdentifier,"com.lofiscifi.segcam"),"wrong identity");
    if (argc == 3 && !strcmp(argv[2],"cases")) return stream_cases();
    host.host=props_new(); host.fetchSuite=fetch_suite; plugin->setHost(&host);
    CHECK(action(kOfxActionLoad,NULL,NULL,NULL)==kOfxStatOK,"load failed");
    if (argc == 3) return export_after_edit();
#ifdef _WIN32
    if (argc == 7) return quit(argv);
#endif
    if (argc != 9) return 2;
    int status=stream(argv);
    action(kOfxActionUnload,NULL,NULL,NULL);
    return status;
}
/* Destroys an instance and frees what the host holds for it. */
static void instance_free(OfxImageEffectHandle e) {
    CHECK(action(kOfxActionDestroyInstance,e,NULL,NULL)==kOfxStatOK,"destroy failed");
    for(int i=0;i<e->params.count;i++) free(e->params.params[i].props);
    for(int i=0;i<e->clip_count;i++) free(e->clips[i].props);
    free(e->params.props); free(e->props); free(e);
}
/* One sequence, with main's arguments. Returns 1 if a check of its own failed. */
static int stream(char **argv) {
    int failed_before=failures;
    int mode=atoi(argv[4]), top=atoi(argv[6]), premult=atoi(argv[7]), order=atoi(argv[8]);
    const char *depth=atoi(argv[5])==8?kOfxBitDepthByte:atoi(argv[5])==16?kOfxBitDepthShort:kOfxBitDepthFloat;
    FILE *in=fopen(argv[2],"rb"), *out=fopen(argv[3],"wb");
    if (!in || !out) return 2;
    for(int t=0;t<32;t++) {
        history[t]=img_new(0,0,320,180,depth); history[t].top_down=top;
        history[t].premultiplied=premult==1;
        for(int y=179;y>=0;y--) for(int x=0;x<320;x++) {
            unsigned char argb[4]; if(fread(argb,1,4,in)!=4) return 2;
            float *p=at(&history[t],x,y);
            p[0]=argb[1]/255.f; p[1]=argb[2]/255.f; p[2]=argb[3]/255.f; p[3]=argb[0]/255.f;
            /* Raw fixture already uses the desired alpha convention. */
        }
        int saved=history[t].premultiplied; history[t].premultiplied=0; store(&history[t]); history[t].premultiplied=saved;
        history_props[t]=image_props(&history[t]);
    }
    fclose(in);
    output=img_new(0,0,320,180,depth); output.top_down=top; output.premultiplied=premult==1; output_props=image_props(&output);
    temporal_image=temporal;
    int frames[32], count=32;
    for(int t=0;t<32;t++) frames[t]=order==1?31-t:t;
    /* Resolve's playback falling behind: in order, skipping frame 12 after a run of single
       steps, so the renders from there on are live. */
    if(order==6) {
        as_resolve=1;
        setString(host.host,kOfxPropName,0,"DaVinci Resolve");
        count=31;
        for(int i=12;i<31;i++) frames[i]=i+1;
    }
    if(order==2) {
        unsigned seed=12345;
        for(int i=31;i>0;i--) { seed=seed*1103515245u+12345u; int j=(int)((seed>>16)%(unsigned)(i+1)); int s=frames[i]; frames[i]=frames[j]; frames[j]=s; }
    }
    static unsigned char rendered[32][320*180*4];
    int retries=0;
    const char *removal=getenv("VFX_OFX_REMOVE_DEVICE_AFTER");
    /* The idle instance's render counts first, so renders count one ahead of frames. */
    int removal_at=removal?frames[atoi(removal)-1]:-1;
    OfxImageEffectHandle e=instance(mode,premult);
    /* A second instance renders frame 10 once, on the device, and then idles, as Resolve keeps
       instances it doesn't render with: what it holds on a lost device has to go without a
       render. */
    OfxImageEffectHandle idle=order>=4?instance(mode,premult):NULL;
    for(int i=0;i<count;i++) {
        int t=frames[i];
        if(idle && i==10) {
            OfxPropertySetHandle args=props_new();
            setDouble(args,kOfxPropTime,0,t);
            int window[4]={0,0,320,180}; setIntN(args,kOfxImageEffectPropRenderWindow,4,window);
            CHECK(action(kOfxImageEffectActionRender,idle,args,NULL)==kOfxStatOK,"the idle instance's render failed");
        }
        if(order==3 && i) { instance_free(e); e=instance(mode,premult); }
        OfxPropertySetHandle args=props_new(), needed=props_new();
        setDouble(args,kOfxPropTime,0,t);
        int window[4]={0,0,320,180}; setIntN(args,kOfxImageEffectPropRenderWindow,4,window);
        CHECK(action(kOfxImageEffectActionGetFramesNeeded,e,args,needed)==kOfxStatOK,"frames needed failed");
        Prop *range=find(needed,"OfxImageClipPropFrameRange_Source",0);
        int back=mode==3?123:64;
        CHECK(range && range->dbl[0]==t-back && range->dbl[1]==t,"wrong frame range");
        reads=0;
        /* Paced as playback is, so segcam's device opens before the removal. */
        if(order>=4) wait_ms(100);
        OfxStatus status=action(kOfxImageEffectActionRender,e,args,NULL);
        for(int tries=0;status!=kOfxStatOK && order==4 && tries<200;tries++) {
            retries++; wait_ms(50); reads=0;
            status=action(kOfxImageEffectActionRender,e,args,NULL);
        }
        CHECK(status==kOfxStatOK,"render failed at %d",t);
        /* The plugin renders the frame that meets a removal twice, reading its frames again. */
        int most=((t<back?t:back)+1)*(removal_at==t?2:1);
        CHECK(images_out==0,"image leak"); CHECK(reads<=most,"read %d frames at %d",reads,t);
        output.premultiplied=0; load(&output); output.premultiplied=premult==1;
        unsigned char *frame=rendered[t];
        for(int y=179;y>=0;y--) for(int x=0;x<320;x++) {
            float *p=at(&output,x,y); int order4[4]={3,0,1,2};
            for(int c=0;c<4;c++) *frame++=(unsigned char)(fminf(1,fmaxf(0,p[order4[c]]))*255+0.5f);
        }
        free(args); free(needed);
    }
    instance_free(e);
    if(idle) instance_free(idle);
    for(int t=0;t<32;t++) { free(history[t].pixels); free(history[t].data); free(history_props[t]); }
    free(output.pixels); free(output.data); free(output_props);
    if(order==4 && getenv("VFX_OFX_REMOVE_DEVICE_AFTER")) {
        CHECK(retries==0,"%d renders failed after the device was removed",retries);
        CHECK(errors_shown==0,"the removal showed an error: %s",last_error);
    }
    if(order==4) printf("renders tried again: %d\n",retries);
    if(order==6) {
        CHECK(errors_shown==0,"playback showed an error: %s",last_error);
        if(!failures) printf("playback removal: no render failed, no error shown\n");
    }
    fwrite(rendered,1,sizeof rendered,out);
    fclose(out);
    printf("mode %d depth %s top %d premult %d order %d: %d failures\n",mode,depth,top,premult,order,failures-failed_before);
    return failures>failed_before;
}
/* Runs the sequences stdin names, a line each with main's arguments from the input on, separated
   by tabs, all in this process and so on one device. Prints `case done CODE` after each. */
static int stream_cases(void) {
    host.host=props_new(); host.fetchSuite=fetch_suite; plugin->setHost(&host);
    CHECK(action(kOfxActionLoad,NULL,NULL,NULL)==kOfxStatOK,"load failed");
    char line[4096];
    while(fgets(line,sizeof line,stdin)) {
        line[strcspn(line,"\r\n")]=0;
        char *argv[9]={"host","plugin"};
        int argc=2;
        for(char *field=strtok(line,"\t");field && argc<9;field=strtok(NULL,"\t")) argv[argc++]=field;
        printf("case done %d\n",argc==9?stream(argv):2);
        fflush(stdout);
    }
    CHECK(action(kOfxActionUnload,NULL,NULL,NULL)==kOfxStatOK,"unload failed");
    return failures?1:0;
}
