// granola-et-capture: records microphone + system audio while Granola is recording.
// Build: see build.sh. Objective-C because the installed Swift toolchain rejects the SDK.
#import <AVFoundation/AVFoundation.h>
#import <CoreAudio/AudioHardwareTapping.h>
#import <CoreAudio/CATapDescription.h>
#import <CoreAudio/CoreAudio.h>
#import <Foundation/Foundation.h>

static NSString *const kGranolaBundlePrefix = @"com.granola.app";
static const double kRate = 16000;

static void Log(NSString *fmt, ...) NS_FORMAT_FUNCTION(1, 2);
static void Log(NSString *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    NSString *msg = [[NSString alloc] initWithFormat:fmt arguments:args];
    va_end(args);
    NSISO8601DateFormatter *f = [NSISO8601DateFormatter new];
    printf("[%s] %s\n", [f stringFromDate:[NSDate date]].UTF8String, msg.UTF8String);
    fflush(stdout);
}

#pragma mark - CoreAudio helpers

static AudioObjectPropertyAddress Addr(AudioObjectPropertySelector sel) {
    return (AudioObjectPropertyAddress){sel, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
}

static BOOL ReadUInt32(AudioObjectID obj, AudioObjectPropertySelector sel, UInt32 *out) {
    AudioObjectPropertyAddress a = Addr(sel);
    UInt32 size = sizeof(UInt32);
    return AudioObjectGetPropertyData(obj, &a, 0, NULL, &size, out) == noErr;
}

static NSString *ReadString(AudioObjectID obj, AudioObjectPropertySelector sel) {
    AudioObjectPropertyAddress a = Addr(sel);
    CFStringRef s = NULL;
    UInt32 size = sizeof(CFStringRef);
    if (AudioObjectGetPropertyData(obj, &a, 0, NULL, &size, &s) != noErr || !s) return nil;
    return (__bridge_transfer NSString *)s;
}

@interface AudioProc : NSObject
@property pid_t pid;
@property NSString *bundleID;
@property BOOL input, output;
@end
@implementation AudioProc
@end

static NSArray<AudioProc *> *ListAudioProcesses(void) {
    AudioObjectPropertyAddress a = Addr(kAudioHardwarePropertyProcessObjectList);
    UInt32 size = 0;
    if (AudioObjectGetPropertyDataSize(kAudioObjectSystemObject, &a, 0, NULL, &size) != noErr || size == 0) return @[];
    UInt32 n = size / sizeof(AudioObjectID);
    AudioObjectID *ids = calloc(n, sizeof(AudioObjectID));
    NSMutableArray *out = [NSMutableArray array];
    if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &a, 0, NULL, &size, ids) == noErr) {
        for (UInt32 i = 0; i < size / sizeof(AudioObjectID); i++) {
            UInt32 pid = 0, in = 0, outp = 0;
            if (!ReadUInt32(ids[i], kAudioProcessPropertyPID, &pid)) continue;
            ReadUInt32(ids[i], kAudioProcessPropertyIsRunningInput, &in);
            ReadUInt32(ids[i], kAudioProcessPropertyIsRunningOutput, &outp);
            AudioProc *p = [AudioProc new];
            p.pid = (pid_t)pid;
            p.bundleID = ReadString(ids[i], kAudioProcessPropertyBundleID) ?: @"";
            p.input = in == 1;
            p.output = outp == 1;
            [out addObject:p];
        }
    }
    free(ids);
    return out;
}

// Granola opens the microphone only while it transcribes, so its input state is its recording state.
static BOOL GranolaIsRecording(NSArray<AudioProc *> *procs) {
    pid_t me = getpid();
    for (AudioProc *p in procs)
        if (p.pid != me && p.input && [p.bundleID hasPrefix:kGranolaBundlePrefix]) return YES;
    return NO;
}

static BOOL GranolaIsRunning(void) {
    NSTask *t = [NSTask new];
    t.executableURL = [NSURL fileURLWithPath:@"/usr/bin/pgrep"];
    t.arguments = @[ @"-x", @"Granola" ];
    t.standardOutput = [NSFileHandle fileHandleWithNullDevice];
    t.standardError = [NSFileHandle fileHandleWithNullDevice];
    if (![t launchAndReturnError:nil]) return NO;
    [t waitUntilExit];
    return t.terminationStatus == 0;
}

static AudioObjectID ProcessObjectForPID(pid_t pid) {
    AudioObjectPropertyAddress a = Addr(kAudioHardwarePropertyTranslatePIDToProcessObject);
    AudioObjectID obj = kAudioObjectUnknown;
    UInt32 size = sizeof(obj);
    AudioObjectGetPropertyData(kAudioObjectSystemObject, &a, sizeof(pid), &pid, &size, &obj);
    return obj;
}

static NSString *DefaultOutputUID(void) {
    UInt32 dev = 0;
    if (!ReadUInt32(kAudioObjectSystemObject, kAudioHardwarePropertyDefaultSystemOutputDevice, &dev)) return nil;
    return ReadString(dev, kAudioDevicePropertyDeviceUID);
}

#pragma mark - WavWriter

@interface InputChunk : NSObject
@property AVAudioPCMBuffer *buffer;
@property NSDate *end;
@property AudioTimeStamp time;
@property Float64 rate, fallback;
@end
@implementation InputChunk @end

// 16 kHz mono 16-bit WAV kept aligned to wall-clock time since `origin`: gaps longer than
// half a second (pauses, device switches, dropouts) are filled with silence.
@interface WavWriter : NSObject
@property NSDate *cutoff;
- (instancetype)initWithURL:(NSURL *)url origin:(NSDate *)origin error:(NSError **)error;
- (void)append:(AVAudioPCMBuffer *)buffer inputTime:(const AudioTimeStamp *)inputTime;
- (void)updateInputRate:(Float64)rate final:(BOOL)final;
- (void)closeAt:(NSDate *)end;
@end

@implementation WavWriter {
    dispatch_queue_t _queue;
    AVAudioFile *_file;
    AVAudioFormat *_target;
    NSDate *_origin;
    AVAudioFramePosition _written;
    AVAudioConverter *_converter;
    AVAudioFormat *_converterSource;
    NSMutableArray<InputChunk *> *_pending;
    NSUInteger _pendingBytes, _groupStart;
    Float64 _inputRate, _nominalRate, _fallbackRate, _cadenceRate;
    BOOL _rateChanged, _closed;
}

- (instancetype)initWithURL:(NSURL *)url origin:(NSDate *)origin error:(NSError **)error {
    if (!(self = [super init])) return nil;
    _queue = dispatch_queue_create("wav", DISPATCH_QUEUE_SERIAL);
    _pending = [NSMutableArray array];
    _origin = origin;
    _target = [[AVAudioFormat alloc] initWithCommonFormat:AVAudioPCMFormatFloat32 sampleRate:kRate channels:1 interleaved:NO];
    NSDictionary *settings = @{
        AVFormatIDKey : @(kAudioFormatLinearPCM),
        AVSampleRateKey : @(kRate),
        AVNumberOfChannelsKey : @1,
        AVLinearPCMBitDepthKey : @16,
        AVLinearPCMIsFloatKey : @NO,
        AVLinearPCMIsBigEndianKey : @NO,
    };
    _file = [[AVAudioFile alloc] initForWriting:url settings:settings commonFormat:AVAudioPCMFormatFloat32 interleaved:NO error:error];
    return _file ? self : nil;
}

static AVAudioPCMBuffer *CopyBuffer(AVAudioPCMBuffer *b, AVAudioFrameCount start, AVAudioFrameCount count) {
    AVAudioPCMBuffer *out = [[AVAudioPCMBuffer alloc] initWithPCMFormat:b.format frameCapacity:count];
    if (!out) return nil;
    out.frameLength = count;
    UInt32 offset = start * b.format.streamDescription->mBytesPerFrame;
    const AudioBufferList *src = b.audioBufferList;
    AudioBufferList *dst = out.mutableAudioBufferList;
    for (UInt32 i = 0; i < src->mNumberBuffers && i < dst->mNumberBuffers; i++) {
        AudioBuffer in = src->mBuffers[i], target = dst->mBuffers[i];
        if (in.mData && target.mData && in.mDataByteSize > offset)
            memcpy(target.mData, (char *)in.mData + offset, MIN(in.mDataByteSize - offset, target.mDataByteSize));
    }
    return out;
}

static Float64 RoundedRate(double measured, Float64 nominal) {
    if (fabs(measured - nominal) < nominal * 0.005) return nominal;
    static const Float64 rates[] = {8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000, 176400, 192000};
    for (size_t i = 0; i < sizeof(rates) / sizeof(*rates); i++)
        if (fabs(measured - rates[i]) < rates[i] * 0.005) return rates[i];
    return 0;
}

- (void)writePending:(NSDate *)cutoff {
    for (InputChunk *chunk in _pending.reverseObjectEnumerator) {
        if (!chunk.end && !cutoff) return;
        chunk.rate = chunk.rate ?: chunk.fallback ?: _fallbackRate ?: chunk.buffer.format.sampleRate;
        if (chunk.end) continue;
        chunk.end = cutoff;
        cutoff = [cutoff dateByAddingTimeInterval:-(chunk.buffer.frameLength / chunk.rate)];
    }
    for (InputChunk *chunk in _pending) {
        AVAudioPCMBuffer *buffer = chunk.buffer;
        if (chunk.rate != buffer.format.sampleRate) {
            AudioStreamBasicDescription asbd = *buffer.format.streamDescription;
            asbd.mSampleRate = chunk.rate;
            AVAudioFormat *format = [[AVAudioFormat alloc] initWithStreamDescription:&asbd];
            buffer = [[AVAudioPCMBuffer alloc] initWithPCMFormat:format bufferListNoCopy:buffer.audioBufferList deallocator:nil];
        }
        [self write:buffer endingAt:chunk.end];
    }
    [_pending removeAllObjects];
    _cadenceRate = _pendingBytes = _groupStart = 0;
}

- (void)updateInputRate:(Float64)rate final:(BOOL)final {
    NSDate *cutoff = self.cutoff;
    dispatch_async(_queue, ^{
        BOOL matches = fabs(rate - self->_cadenceRate) < rate * 0.005;
        BOOL unchanged = rate && rate == self->_nominalRate && !matches;
        if (!final && unchanged && (self->_inputRate || self->_fallbackRate != rate)) {
            self->_fallbackRate = self->_inputRate ?: rate;
            return;
        }
        self->_fallbackRate = self->_inputRate ?: self->_fallbackRate;
        self->_rateChanged = !final && rate && (self->_rateChanged || rate != self->_nominalRate);
        if (rate) {
            for (NSUInteger i = 0; i < self->_pending.count; i++) {
                InputChunk *chunk = self->_pending[i];
                if (i < self->_groupStart) chunk.rate = chunk.rate ?: chunk.fallback ?: rate;
                else if (!chunk.rate || matches) chunk.rate = rate;
            }
            if (!unchanged) self->_cadenceRate = 0;
            self->_nominalRate = rate;
        }
        if (final) { [self writePending:cutoff]; self->_nominalRate = self->_fallbackRate = 0; }
        self->_inputRate = final ? 0 : rate;
    });
}

// Safe to call from a realtime callback: copies, then writes on a serial queue.
- (void)append:(AVAudioPCMBuffer *)buffer inputTime:(const AudioTimeStamp *)inputTime {
    NSDate *now = [NSDate date];
    NSDate *cutoff = self.cutoff;
    if (!inputTime && cutoff) return;
    AVAudioPCMBuffer *copy = CopyBuffer(buffer, 0, buffer.frameLength);
    if (!copy) return;
    if (!inputTime) {
        dispatch_async(_queue, ^{ [self write:copy endingAt:now]; });
        return;
    }
    AudioTimeStamp time = *inputTime;
    dispatch_async(_queue, ^{
        InputChunk *previous = self->_pending.lastObject;
        BOOL needsRate = self->_inputRate && self->_inputRate != self->_nominalRate;
        if (previous) {
            AVAudioFrameCount frames = previous.buffer.frameLength;
            AudioTimeStamp start = previous.time;
            UInt32 flags = start.mFlags & time.mFlags;
            BOOL samples = flags & kAudioTimeStampSampleTimeValid, host = flags & kAudioTimeStampHostTimeValid;
            BOOL reset = (samples && time.mSampleTime <= start.mSampleTime) || (host && time.mHostTime <= start.mHostTime);
            BOOL gap = reset || (samples && time.mSampleTime - start.mSampleTime != frames);
            double seconds = !gap && samples && host && start.mHostTime ? [AVAudioTime secondsForHostTime:time.mHostTime - start.mHostTime] : 0;
            Float64 measured = seconds ? RoundedRate(frames / seconds, previous.rate ?: previous.buffer.format.sampleRate) : 0;
            needsRate = reset || (needsRate && !measured);
            if (measured) {
                for (NSUInteger i = self->_groupStart; i < self->_pending.count; i++) self->_pending[i].rate = measured;
                if (!self->_rateChanged) self->_inputRate = measured;
                self->_cadenceRate = 0;
            }
            if (previous.rate && !self->_cadenceRate && (!self->_groupStart || self->_rateChanged)) [self writePending:nil];
            if (gap || needsRate || measured || frames != copy.frameLength) self->_groupStart = self->_pending.count;
            if (frames && frames != copy.frameLength && previous.rate == self->_inputRate)
                self->_cadenceRate = previous.rate * copy.frameLength / frames;
        }
        if (needsRate && !self->_rateChanged) {
            self->_fallbackRate = self->_inputRate ?: self->_fallbackRate;
            self->_inputRate = self->_cadenceRate = 0;
        }
        self->_rateChanged = NO;
        InputChunk *chunk = [InputChunk new];
        chunk.rate = self->_inputRate;
        chunk.fallback = self->_fallbackRate;
        chunk.buffer = copy;
        chunk.time = time;
        chunk.end = cutoff ? nil : now;
        [self->_pending addObject:chunk];
        if (cutoff || (self->_inputRate && !self->_cadenceRate && !self->_groupStart)) return;
        self->_pendingBytes += copy.frameLength * copy.format.streamDescription->mBytesPerFrame * copy.audioBufferList->mNumberBuffers;
        if (self->_pendingBytes >= 4 * 1024 * 1024) [self writePending:nil];
        else if (self->_pending.count == 1) {
            __weak InputChunk *first = chunk;
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC), self->_queue, ^{
                if (first && first == self->_pending.firstObject) [self writePending:nil];
            });
        }
    });
}

- (void)closeAt:(NSDate *)end {
    dispatch_sync(_queue, ^{
        [self padUntilSeconds:[end timeIntervalSinceDate:self->_origin]];
        self->_closed = YES;
        self->_file = nil;  // releasing the file finalizes the WAV header
    });
}

- (void)write:(AVAudioPCMBuffer *)buffer endingAt:(NSDate *)time {
    if (_closed) return;
    AVAudioPCMBuffer *mono = [self convert:buffer];
    if (!mono || mono.frameLength == 0) return;
    [self padUntilSeconds:[time timeIntervalSinceDate:_origin] - mono.frameLength / kRate];
    NSError *err = nil;
    if ([_file writeFromBuffer:mono error:&err]) _written += mono.frameLength;
    else Log(@"wav write failed: %@", err);
}

- (void)padUntilSeconds:(double)seconds {
    AVAudioFramePosition missing = (AVAudioFramePosition)(seconds * kRate) - _written;
    if (missing / kRate <= 0.5 || !_file) return;
    AVAudioPCMBuffer *zeros = [[AVAudioPCMBuffer alloc] initWithPCMFormat:_target frameCapacity:16000];
    while (missing > 0) {
        AVAudioFrameCount n = (AVAudioFrameCount)MIN(16000, missing);
        zeros.frameLength = n;
        memset(zeros.floatChannelData[0], 0, n * sizeof(float));
        if (![_file writeFromBuffer:zeros error:nil]) return;
        _written += n;
        missing -= n;
    }
}

- (AVAudioPCMBuffer *)convert:(AVAudioPCMBuffer *)input {
    if (![_converterSource isEqual:input.format]) {
        _converter = [[AVAudioConverter alloc] initFromFormat:input.format toFormat:_target];
        _converter.downmix = YES;
        _converterSource = input.format;
    }
    if (!_converter) return nil;
    AVAudioFrameCount cap = (AVAudioFrameCount)(input.frameLength * kRate / input.format.sampleRate) + 64;
    AVAudioPCMBuffer *out = [[AVAudioPCMBuffer alloc] initWithPCMFormat:_target frameCapacity:cap];
    __block AVAudioFrameCount consumed = 0;
    NSError *err = nil;
    [_converter convertToBuffer:out error:&err withInputFromBlock:^AVAudioBuffer *(AVAudioPacketCount n, AVAudioConverterInputStatus *status) {
        AVAudioFrameCount count = MIN(n, input.frameLength - consumed);
        if (!count) { *status = AVAudioConverterInputStatus_NoDataNow; return nil; }
        AVAudioPCMBuffer *part = count == input.frameLength ? input : CopyBuffer(input, consumed, count);
        consumed += count;
        *status = part ? AVAudioConverterInputStatus_HaveData : AVAudioConverterInputStatus_NoDataNow;
        return part;
    }];
    if (err) { Log(@"convert failed: %@", err); return nil; }
    return out;
}
@end

#pragma mark - Capture sources

@protocol CaptureSource <NSObject>
- (BOOL)start:(NSError **)error;
- (void)stop;
@end

static NSError *CAError(NSString *what, OSStatus status) {
    return [NSError errorWithDomain:@"granola-et" code:status userInfo:@{NSLocalizedDescriptionKey : [NSString stringWithFormat:@"%@ failed (OSStatus %d)", what, (int)status]}];
}

@interface MicCapture : NSObject <CaptureSource>
- (instancetype)initWithWriter:(WavWriter *)writer;
@end

@implementation MicCapture {
    WavWriter *_writer;
    AVAudioEngine *_engine;
    id _observer;
}
- (instancetype)initWithWriter:(WavWriter *)writer { if ((self = [super init])) _writer = writer; return self; }

- (BOOL)start:(NSError **)error {
    AVAudioEngine *engine = [AVAudioEngine new];
    AVAudioInputNode *input = engine.inputNode;
    AVAudioFormat *format = [input outputFormatForBus:0];
    if (format.sampleRate <= 0 || format.channelCount == 0) {
        if (error) *error = CAError(@"microphone has no input format", -1);
        return NO;
    }
    WavWriter *writer = _writer;
    [input installTapOnBus:0 bufferSize:4096 format:format block:^(AVAudioPCMBuffer *buffer, AVAudioTime *when) {
        [writer append:buffer inputTime:NULL];
    }];
    [engine prepare];
    if (![engine startAndReturnError:error]) return NO;
    _engine = engine;
    __weak MicCapture *weakSelf = self;
    // Input device switches (headset, AirPods) stop the engine; restart on the new device.
    _observer = [[NSNotificationCenter defaultCenter] addObserverForName:AVAudioEngineConfigurationChangeNotification object:engine queue:[NSOperationQueue mainQueue] usingBlock:^(NSNotification *n) {
        Log(@"microphone configuration changed; restarting microphone capture");
        [weakSelf stop];
        NSError *e = nil;
        if (![weakSelf start:&e]) Log(@"microphone restart failed: %@", e);
    }];
    return YES;
}

- (void)stop {
    if (_observer) [[NSNotificationCenter defaultCenter] removeObserver:_observer];
    _observer = nil;
    [_engine.inputNode removeTapOnBus:0];
    [_engine stop];
    _engine = nil;
}
@end

@interface SystemAudioCapture : NSObject <CaptureSource>
- (instancetype)initWithWriter:(WavWriter *)writer;
@end

@implementation SystemAudioCapture {
    WavWriter *_writer;
    AudioObjectID _tap, _aggregate;
    AudioDeviceIOProcID _proc;
    dispatch_queue_t _ioQueue;
    AudioObjectPropertyListenerBlock _listener, _rateListener;
    dispatch_source_t _rateWatch;
    Float64 _lastRate;
}

- (instancetype)initWithWriter:(WavWriter *)writer {
    if ((self = [super init])) {
        _writer = writer;
        _ioQueue = dispatch_queue_create("system-audio-io", DISPATCH_QUEUE_SERIAL);
    }
    return self;
}

- (BOOL)start:(NSError **)error {
    AudioObjectID me = ProcessObjectForPID(getpid());
    NSArray *exclude = me == kAudioObjectUnknown ? @[] : @[ @(me) ];
    CATapDescription *desc = [[CATapDescription alloc] initStereoGlobalTapButExcludeProcesses:exclude];
    desc.UUID = [NSUUID UUID];
    desc.muteBehavior = CATapUnmuted;
    desc.privateTap = YES;
    desc.name = @"granola-et system audio";

    OSStatus st = AudioHardwareCreateProcessTap(desc, &_tap);
    if (st != noErr) { if (error) *error = CAError(@"create process tap", st); return NO; }

    NSString *outputUID = DefaultOutputUID();
    if (!outputUID) { if (error) *error = CAError(@"find output device", -1); [self stop]; return NO; }
    NSDictionary *agg = @{
        @kAudioAggregateDeviceNameKey : @"granola-et-tap",
        @kAudioAggregateDeviceUIDKey : [NSUUID UUID].UUIDString,
        @kAudioAggregateDeviceMainSubDeviceKey : outputUID,
        @kAudioAggregateDeviceIsPrivateKey : @YES,
        @kAudioAggregateDeviceIsStackedKey : @NO,
        @kAudioAggregateDeviceTapAutoStartKey : @YES,
        @kAudioAggregateDeviceSubDeviceListKey : @[ @{@kAudioSubDeviceUIDKey : outputUID} ],
        @kAudioAggregateDeviceTapListKey : @[ @{@kAudioSubTapDriftCompensationKey : @YES, @kAudioSubTapUIDKey : desc.UUID.UUIDString} ],
    };
    st = AudioHardwareCreateAggregateDevice((__bridge CFDictionaryRef)agg, &_aggregate);
    if (st != noErr) { if (error) *error = CAError(@"create aggregate device", st); [self stop]; return NO; }

    AudioObjectPropertyAddress a = Addr(kAudioTapPropertyFormat);
    AudioStreamBasicDescription asbd = {0};
    UInt32 size = sizeof(asbd);
    st = AudioObjectGetPropertyData(_tap, &a, 0, NULL, &size, &asbd);
    if (st != noErr) { if (error) *error = CAError(@"read tap format", st); [self stop]; return NO; }
    AVAudioFormat *format = [[AVAudioFormat alloc] initWithStreamDescription:&asbd];
    st = [self createIOProcWithFormat:format];
    if (st != noErr) { if (error) *error = CAError(@"create IO proc", st); [self stop]; return NO; }
    st = AudioDeviceStart(_aggregate, _proc);
    if (st != noErr) { if (error) *error = CAError(@"start aggregate device", st); [self stop]; return NO; }
    [self watchDefaultOutput];
    return YES;
}

- (void)stop {
    if (_proc) AudioDeviceStop(_aggregate, _proc);
    if (_rateWatch) {
        dispatch_sync(_ioQueue, ^{ dispatch_source_cancel(self->_rateWatch); });
        [_writer updateInputRate:[self readRate] final:YES];
        _rateWatch = nil;
    }
    [self unwatchDefaultOutput];
    if (_rateListener) {
        AudioObjectPropertyAddress a = Addr(kAudioDevicePropertyNominalSampleRate);
        AudioObjectRemovePropertyListenerBlock(_aggregate, &a, dispatch_get_main_queue(), _rateListener);
        _rateListener = nil;
    }
    if (_aggregate != kAudioObjectUnknown) {
        if (_proc) AudioDeviceDestroyIOProcID(_aggregate, _proc);
        AudioHardwareDestroyAggregateDevice(_aggregate);
    }
    if (_tap != kAudioObjectUnknown) AudioHardwareDestroyProcessTap(_tap);
    _proc = NULL;
    _aggregate = _tap = kAudioObjectUnknown;
}

- (Float64)readRate {
    AudioObjectPropertyAddress a = Addr(kAudioDevicePropertyNominalSampleRate);
    Float64 rate = 0;
    UInt32 size = sizeof(rate);
    OSStatus st = AudioObjectGetPropertyData(_aggregate, &a, 0, NULL, &size, &rate);
    if (st != noErr || !isfinite(rate) || rate <= 0) rate = 0;
    if (!rate && _lastRate) Log(@"could not read the system audio rate (OSStatus %d)", (int)st);
    if (rate && rate != _lastRate) Log(@"system audio arrives at %.0f Hz", rate);
    return _lastRate = rate;
}

- (OSStatus)createIOProcWithFormat:(AVAudioFormat *)format {
    AudioObjectPropertyAddress a = Addr(kAudioDevicePropertyNominalSampleRate);
    if (!format) return kAudioDeviceUnsupportedFormatError;
    dispatch_source_t watch = _rateWatch = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dispatch_get_main_queue());
    _lastRate = -1;
    __weak SystemAudioCapture *weakSelf = self;
    __weak dispatch_source_t weakWatch = watch;
    WavWriter *writer = _writer;
    dispatch_queue_t ioQueue = _ioQueue;
    dispatch_block_t refresh = ^{
        dispatch_source_t active = weakWatch;
        if (!active || dispatch_source_testcancel(active)) return;
        Float64 rate = [weakSelf readRate];
        dispatch_async(ioQueue, ^{ [writer updateInputRate:rate final:NO]; });
    };
    AudioObjectPropertyListenerBlock listener = ^(UInt32 n, const AudioObjectPropertyAddress *addrs) { refresh(); };
    OSStatus st = AudioObjectAddPropertyListenerBlock(_aggregate, &a, dispatch_get_main_queue(), listener);
    if (st == noErr) _rateListener = listener;
    else Log(@"could not watch the system audio rate (OSStatus %d)", (int)st);
    dispatch_source_set_timer(watch, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC), NSEC_PER_SEC, NSEC_PER_MSEC * 50);
    dispatch_source_set_event_handler(watch, refresh);
    dispatch_resume(watch);
    refresh();
    return AudioDeviceCreateIOProcIDWithBlock(&_proc, _aggregate, ioQueue, ^(const AudioTimeStamp *now, const AudioBufferList *input, const AudioTimeStamp *inTime, AudioBufferList *output, const AudioTimeStamp *outTime) {
        if (dispatch_source_testcancel(watch)) return;
        AVAudioPCMBuffer *buf = [[AVAudioPCMBuffer alloc] initWithPCMFormat:format bufferListNoCopy:input deallocator:nil];
        if (buf) [writer append:buf inputTime:inTime ?: &(AudioTimeStamp){0}];
    });
}

// The aggregate device is clocked by the output device; rebuild when the user switches output.
- (void)watchDefaultOutput {
    AudioObjectPropertyAddress a = Addr(kAudioHardwarePropertyDefaultSystemOutputDevice);
    dispatch_source_t watch = _rateWatch;
    __weak SystemAudioCapture *weakSelf = self;
    _listener = ^(UInt32 n, const AudioObjectPropertyAddress *addrs) {
        if (dispatch_source_testcancel(watch)) return;
        Log(@"output device changed; restarting system audio capture");
        [weakSelf stop];
        NSError *e = nil;
        if (![weakSelf start:&e]) Log(@"system audio restart failed: %@", e);
    };
    AudioObjectAddPropertyListenerBlock(kAudioObjectSystemObject, &a, dispatch_get_main_queue(), _listener);
}

- (void)unwatchDefaultOutput {
    if (!_listener) return;
    AudioObjectPropertyAddress a = Addr(kAudioHardwarePropertyDefaultSystemOutputDevice);
    AudioObjectRemovePropertyListenerBlock(kAudioObjectSystemObject, &a, dispatch_get_main_queue(), _listener);
    _listener = nil;
}
@end

#pragma mark - Session

// Audio goes to <queue>/<id>.recording/ until finalized; the rename to <queue>/<id>/ marks the job ready.
@interface Session : NSObject
@property(readonly) NSString *sessionID;
@property(readonly) NSDate *started;
@property(readonly) BOOL capturing;
@property(readonly) NSURL *dirURL;
- (instancetype)initWithQueue:(NSURL *)queue error:(NSError **)error;
- (void)resume;
- (NSDate *)pause;
- (NSURL *)finalizeWithReason:(NSString *)reason;
@end

@implementation Session {
    NSURL *_queue, *_dir;
    WavWriter *_mic, *_system;
    NSMutableArray<id<CaptureSource>> *_sources;
    NSDate *_captureStart;
    double _captured;
}

- (instancetype)initWithQueue:(NSURL *)queue error:(NSError **)error {
    if (!(self = [super init])) return nil;
    _started = [NSDate date];
    NSDateFormatter *f = [NSDateFormatter new];
    f.locale = [NSLocale localeWithLocaleIdentifier:@"en_US_POSIX"];
    f.dateFormat = @"yyyyMMdd-HHmmss";
    _sessionID = [f stringFromDate:_started];
    _queue = queue;
    _dir = [queue URLByAppendingPathComponent:[_sessionID stringByAppendingString:@".recording"] isDirectory:YES];
    if (![[NSFileManager defaultManager] createDirectoryAtURL:_dir withIntermediateDirectories:YES attributes:@{NSFilePosixPermissions : @0700} error:error]) return nil;
    _mic = [[WavWriter alloc] initWithURL:[_dir URLByAppendingPathComponent:@"mic.wav"] origin:_started error:error];
    _system = [[WavWriter alloc] initWithURL:[_dir URLByAppendingPathComponent:@"system.wav"] origin:_started error:error];
    _sources = [NSMutableArray array];
    return (_mic && _system) ? self : nil;
}

- (NSURL *)dirURL { return _dir; }

- (NSArray *)captureSources {
    return @[ @[ @"microphone", [[MicCapture alloc] initWithWriter:_mic] ],
              @[ @"system audio", [[SystemAudioCapture alloc] initWithWriter:_system] ] ];
}

- (void)resume {
    if (_capturing) return;
    _mic.cutoff = _system.cutoff = nil;
    for (NSArray *c in self.captureSources) {
        NSError *e = nil;
        if ([c[1] start:&e]) [_sources addObject:c[1]];
        else Log(@"%@ capture failed to start: %@", c[0], e.localizedDescription);
    }
    _capturing = _sources.count > 0;
    _captureStart = [NSDate date];
    Log(@"session %@: capturing from %lu source(s)", _sessionID, (unsigned long)_sources.count);
}

- (NSDate *)pause {
    NSDate *end = _system.cutoff = _mic.cutoff = NSDate.date;
    if (!_capturing) return end;
    _captured += [end timeIntervalSinceDate:_captureStart];
    for (id<CaptureSource> s in _sources.reverseObjectEnumerator) [s stop];
    [_sources removeAllObjects];
    _capturing = NO;
    Log(@"session %@: paused", _sessionID);
    return end;
}

- (NSURL *)finalizeWithReason:(NSString *)reason {
    NSDate *end = [self pause];
    [_mic closeAt:end];
    [_system closeAt:end];
    NSISO8601DateFormatter *iso = [NSISO8601DateFormatter new];
    NSDictionary *meta = @{
        @"id" : _sessionID,
        @"started_at" : [iso stringFromDate:_started],
        @"ended_at" : [iso stringFromDate:end],
        @"captured_seconds" : @((NSInteger)_captured),
        @"finalized_reason" : reason,
    };
    NSData *data = [NSJSONSerialization dataWithJSONObject:meta options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys error:nil];
    [data writeToURL:[_dir URLByAppendingPathComponent:@"meta.json"] atomically:YES];
    NSURL *ready = [_queue URLByAppendingPathComponent:_sessionID isDirectory:YES];
    NSError *err = nil;
    if (![[NSFileManager defaultManager] moveItemAtURL:_dir toURL:ready error:&err]) {
        Log(@"session %@: finalize failed: %@", _sessionID, err);
        return nil;
    }
    Log(@"session %@: finalized (%@), captured %lds", _sessionID, reason, (long)_captured);
    return ready;
}
@end

// A crash leaves <id>.recording behind; mark it ready so the processor can repair and use it.
static void RecoverInterrupted(NSURL *queue) {
    NSFileManager *fm = [NSFileManager defaultManager];
    for (NSURL *dir in [fm contentsOfDirectoryAtURL:queue includingPropertiesForKeys:nil options:0 error:nil]) {
        if (![dir.pathExtension isEqualToString:@"recording"]) continue;
        NSString *sid = dir.URLByDeletingPathExtension.lastPathComponent;
        NSURL *meta = [dir URLByAppendingPathComponent:@"meta.json"];
        if (![fm fileExistsAtPath:meta.path])
            [[NSJSONSerialization dataWithJSONObject:@{@"id" : sid, @"finalized_reason" : @"recovered-after-crash"} options:0 error:nil] writeToURL:meta atomically:YES];
        NSError *e = nil;
        if ([fm moveItemAtURL:dir toURL:[queue URLByAppendingPathComponent:sid isDirectory:YES] error:&e]) Log(@"recovered interrupted session %@", sid);
        else Log(@"could not recover %@: %@", sid, e);
    }
}

#pragma mark - Watcher

// Runs `cmd verb path` detached; the processor outlives a watcher restart (AbandonProcessGroup).
static void Launch(NSString *cmd, NSString *verb, NSString *path) {
    NSTask *t = [NSTask new];
    t.executableURL = [NSURL fileURLWithPath:cmd];
    t.arguments = @[ verb, path ];
    NSError *e = nil;
    if ([t launchAndReturnError:&e]) Log(@"started processor: %@ %@", verb, path.lastPathComponent);
    else Log(@"could not start processor (%@): %@", verb, e);
}

// Polls once a second: idle -> recording after 2 polls with Granola holding the microphone;
// recording -> paused (capture stops at once) after 3 polls without; paused -> recording on resume;
// paused -> finalized after the grace period or when Granola quits.
@interface Watcher : NSObject
@property NSURL *queue;
@property NSString *onFinish, *onStart;
@property double pauseGrace, maxSession;
- (void)run;
- (void)finish:(NSString *)reason;
@end

@implementation Watcher {
    Session *_session;
    int _on, _off;
    NSDate *_pausedAt;
    NSMutableArray *_signals;
}

- (void)run {
    [[NSFileManager defaultManager] createDirectoryAtURL:_queue withIntermediateDirectories:YES attributes:@{NSFilePosixPermissions : @0700} error:nil];
    RecoverInterrupted(_queue);
    Log(@"watching for Granola recordings; queue %@", _queue.path);
    _signals = [NSMutableArray array];
    for (int sig = 0; sig < 2; sig++) {
        int s = sig == 0 ? SIGTERM : SIGINT;
        signal(s, SIG_IGN);
        dispatch_source_t src = dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL, s, 0, dispatch_get_main_queue());
        dispatch_source_set_event_handler(src, ^{ [self finish:@"watcher-stopped"]; exit(0); });
        dispatch_resume(src);
        [_signals addObject:src];
    }
    [NSTimer scheduledTimerWithTimeInterval:1 repeats:YES block:^(NSTimer *t) { [self tick]; }];
    [[NSRunLoop mainRunLoop] run];
}

- (void)tick {
    BOOL recording = GranolaIsRecording(ListAudioProcesses());
    _on = recording ? _on + 1 : 0;
    _off = recording ? 0 : _off + 1;
    if (_session) {
        if (_session.capturing) {
            if (_off >= 3) _pausedAt = [_session pause];
            else if ([[NSDate date] timeIntervalSinceDate:_session.started] > _maxSession) [self finish:@"max-length"];
        } else if (_on >= 2) {
            [_session resume];
            _pausedAt = nil;
        } else if (_pausedAt && [[NSDate date] timeIntervalSinceDate:_pausedAt] > _pauseGrace) {
            [self finish:@"granola-stopped"];
        } else if (!GranolaIsRunning()) {
            [self finish:@"granola-quit"];
        }
    } else if (_on >= 2) {
        NSError *e = nil;
        _session = [[Session alloc] initWithQueue:_queue error:&e];
        if (!_session) { Log(@"could not open session: %@", e); return; }
        Log(@"Granola started recording; session %@", _session.sessionID);
        [_session resume];
        if (_onStart) Launch(_onStart, @"live", _session.dirURL.path);
    }
}

- (void)finish:(NSString *)reason {
    Session *s = _session;
    if (!s) return;
    _session = nil;
    _pausedAt = nil;
    NSURL *ready = [s finalizeWithReason:reason];
    if (ready && _onFinish) Launch(_onFinish, @"process", ready.path);
}
@end

#pragma mark - main

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        NSArray<NSString *> *args = [NSProcessInfo processInfo].arguments;
        if (args.count < 2) {
            fprintf(stderr, "usage: granola-et-capture probe | watch [--queue DIR] [--on-finish CMD] [--on-start CMD] [--pause-grace S] | record [--seconds N] [--queue DIR]\n");
            return 2;
        }
        NSURL *queue = [[NSFileManager defaultManager].homeDirectoryForCurrentUser URLByAppendingPathComponent:@"Library/Application Support/granola-et/queue" isDirectory:YES];
        NSString *onFinish = nil, *onStart = nil;
        double grace = 120, seconds = 10;
        for (NSUInteger i = 2; i + 1 < args.count; i += 2) {
            NSString *k = args[i], *v = args[i + 1];
            if ([k isEqualToString:@"--queue"]) queue = [NSURL fileURLWithPath:v isDirectory:YES];
            else if ([k isEqualToString:@"--on-finish"]) onFinish = v;
            else if ([k isEqualToString:@"--on-start"]) onStart = v;
            else if ([k isEqualToString:@"--pause-grace"]) grace = v.doubleValue;
            else if ([k isEqualToString:@"--seconds"]) seconds = v.doubleValue;
            else { fprintf(stderr, "unknown option %s\n", k.UTF8String); return 2; }
        }
        NSString *cmd = args[1];
        if ([cmd isEqualToString:@"probe"]) {
            NSArray *procs = ListAudioProcesses();
            for (AudioProc *p in procs)
                if (p.bundleID.length) printf("%d\t%s\tinput=%d\toutput=%d\n", p.pid, p.bundleID.UTF8String, p.input, p.output);
            printf("granola recording: %s\n", GranolaIsRecording(procs) ? "yes" : "no");
            return 0;
        }
        if ([cmd isEqualToString:@"watch"]) {
            Watcher *w = [Watcher new];
            w.queue = queue;
            w.onFinish = onFinish;
            w.onStart = onStart;
            w.pauseGrace = grace;
            w.maxSession = 4 * 3600;
            [w run];
            return 0;
        }
        if ([cmd isEqualToString:@"record"]) {
            [[NSFileManager defaultManager] createDirectoryAtURL:queue withIntermediateDirectories:YES attributes:nil error:nil];
            NSError *e = nil;
            Session *s = [[Session alloc] initWithQueue:queue error:&e];
            if (!s) { fprintf(stderr, "%s\n", e.description.UTF8String); return 1; }
            [s resume];
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(seconds * NSEC_PER_SEC)), dispatch_get_main_queue(), ^{
                NSURL *ready = [s finalizeWithReason:@"manual-test"];
                if (ready) printf("%s\n", ready.path.UTF8String);
                exit(ready ? 0 : 1);
            });
            [[NSRunLoop mainRunLoop] run];
        }
        fprintf(stderr, "unknown command %s\n", cmd.UTF8String);
        return 2;
    }
}
