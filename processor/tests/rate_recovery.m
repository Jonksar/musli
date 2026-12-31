#import <AVFoundation/AVFoundation.h>
#import <CoreAudio/AudioHardwareTapping.h>
#import <CoreAudio/CoreAudio.h>
#include <assert.h>

enum { Tap = 11, Aggregate = 22, TapRate = 44100, Pulses = -1 };
static Float64 nominal = 48000;
static BOOL failRead, failRegistration;
static unsigned reads;
static AudioObjectPropertyListenerBlock rateChanged, outputChanged;
static dispatch_queue_t ioQueue;
static AudioDeviceIOBlock inputBlock;
static dispatch_block_t finalInput;
static dispatch_semaphore_t micStopped;
static const AudioDeviceIOProcID InputProc = (AudioDeviceIOProcID)(uintptr_t)1;

static OSStatus readProperty(AudioObjectID device, const AudioObjectPropertyAddress *address, UInt32 *size, void *value) {
    assert(device == Aggregate && address->mSelector == kAudioDevicePropertyNominalSampleRate);
    assert([NSThread isMainThread] && *size == sizeof(nominal));
    reads++;
    if (failRead) { failRead = NO; return kAudioHardwareUnspecifiedError; }
    *(Float64 *)value = nominal;
    return noErr;
}

static OSStatus setListener(AudioObjectID device, AudioObjectPropertySelector key, AudioObjectPropertyListenerBlock listener, BOOL adding) {
    BOOL rate = key == kAudioDevicePropertyNominalSampleRate;
    assert(rate ? device == Aggregate : key == kAudioHardwarePropertyDefaultSystemOutputDevice);
    if (adding && rate && failRegistration) return kAudioHardwareUnspecifiedError;
    AudioObjectPropertyListenerBlock __strong *slot = rate ? &rateChanged : &outputChanged;
    if (!adding) assert(*slot == listener);
    *slot = adding ? listener : NULL;
    return noErr;
}

static OSStatus createInput(AudioDeviceIOProcID *proc, AudioObjectID device, dispatch_queue_t queue, AudioDeviceIOBlock block) {
    assert(device == Aggregate);
    *proc = InputProc;
    ioQueue = queue;
    inputBlock = block;
    return noErr;
}

static OSStatus stopInput(AudioObjectID device, AudioDeviceIOProcID proc) {
    assert(device == Aggregate && proc == InputProc);
    if (micStopped) [NSThread sleepForTimeInterval:0.6];
    if (finalInput) dispatch_async(ioQueue, finalInput);
    return noErr;
}

#define AudioDeviceDestroyIOProcID(device, proc) assert((device) == Aggregate && (proc) == InputProc)
#define AudioDeviceStop stopInput
#define AudioObjectGetPropertyData(dev, addr, n, qualifier, size, value) readProperty(dev, addr, size, value)
#define AudioObjectAddPropertyListenerBlock(dev, addr, queue, block) setListener(dev, (addr)->mSelector, block, YES)
#define AudioObjectRemovePropertyListenerBlock(dev, addr, queue, block) setListener(dev, (addr)->mSelector, block, NO)
#define AudioDeviceCreateIOProcIDWithBlock createInput
#define AudioHardwareDestroyAggregateDevice(device) assert((device) == Aggregate)
#define AudioHardwareDestroyProcessTap(device) assert((device) == Tap)
#define main capture_main
#include "../../capture/main.m"
#undef main

@interface SyntheticCapture : SystemAudioCapture @end
@implementation SyntheticCapture
- (BOOL)start:(NSError **)error {
    [self setValuesForKeysWithDictionary:@{@"tap": @(Tap), @"aggregate": @(Aggregate)}];
    AVAudioFormat *tap = [[AVAudioFormat alloc] initStandardFormatWithSampleRate:TapRate channels:1];
    assert([self createIOProcWithFormat:tap] == noErr);
    [self watchDefaultOutput];
    return YES;
}
@end

@interface SyntheticSession : Session <CaptureSource> @end
@implementation SyntheticSession
- (BOOL)start:(NSError **)error { return YES; }
- (void)stop { nominal = 48000; dispatch_semaphore_signal(micStopped); }
- (NSArray *)captureSources {
    SyntheticCapture *source = [[SyntheticCapture alloc] initWithWriter:[self valueForKey:@"system"]];
    return @[@[@"mic", self], @[@"system", source]];
}
@end

static WavWriter *mic;
static const AudioTimeStamp NoTimestamp;

static void emit(AudioDeviceIOBlock input, UInt32 rate, UInt32 frames, UInt32 count,
                 int hz, AudioTimeStamp time, double hostStep) {
    AVAudioFormat *format = [[AVAudioFormat alloc] initStandardFormatWithSampleRate:mic ? rate : TapRate channels:1];
    AVAudioPCMBuffer *pcm = [[AVAudioPCMBuffer alloc] initWithPCMFormat:format frameCapacity:frames];
    pcm.frameLength = frames;
    for (UInt32 n = 0; n < count; n++) {
        for (UInt32 i = 0; i < frames; i++) {
            double t = (double)(n * frames + i) / rate;
            BOOL voiced = hz != Pulses || (t >= 0.1 && t < 0.3) || (t >= 0.6 && t < 0.8);
            pcm.floatChannelData[0][i] = voiced ? 0.5 * sin(2 * M_PI * (hz == Pulses ? 6500 : hz) * t) : 0;
        }
        [mic append:pcm system:NO];
        if (input) {
            input(&NoTimestamp, pcm.audioBufferList, time.mFlags ? &time : NULL, pcm.mutableAudioBufferList, &NoTimestamp);
            time.mSampleTime += frames;
            time.mHostTime += [AVAudioTime hostTimeForSeconds:hostStep];
        }
    }
}

static void sendTone(UInt32 rate, UInt32 count, int hz, AudioTimeStamp time, double hostStep) {
    dispatch_sync(ioQueue, ^{ emit(inputBlock, rate, rate / 50, count, hz, time, hostStep); });
}

static void waitForRateRead(void) {
    unsigned before = reads;
    for (int i = 0; i < 250 && reads == before; i++)
        [[NSRunLoop mainRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:0.02]];
    assert(reads > before);
}

static int pauseTest(NSURL *url) {
    Session *session = [[SyntheticSession alloc] initWithQueue:url error:NULL];
    mic = [session valueForKey:@"mic"];
    for (int pass = 0; pass < 2; pass++) {
        nominal = 24000;
        failRead = !pass;
        [session resume];
        if (pass) nominal = 48000;
        emit(nil, 24000, 480, 1, pass ? 4500 : 6500, NoTimestamp, 0);
        finalInput = ^{
            emit(inputBlock, 24000, 480, 1, 6500, NoTimestamp, 0);
            emit(inputBlock, 24000, 480, 1, 5500, NoTimestamp, 0);
        };
        micStopped = dispatch_semaphore_create(0);
        dispatch_async([session valueForKeyPath:@"system.queue"], ^{
            assert(!dispatch_semaphore_wait(micStopped, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC)));
            if (pass) [NSThread sleepForTimeInterval:1.1];
        });
        fprintf(stderr, "%.6f %.6f\n", -session.started.timeIntervalSinceNow, NSDate.date.timeIntervalSince1970);
        if (!pass) {
            [session pause];
            [NSThread sleepUntilDate:[session.started dateByAddingTimeInterval:0.8]];
        }
    }
    return [session finalizeWithReason:@"test"] ? 0 : 1;
}

static void sendMarker(NSString *event, UInt32 rate) {
    if ([event isEqual:@"fallback-size"])
        dispatch_sync(ioQueue, ^{ emit(inputBlock, rate, 1048576, 1, 6500, NoTimestamp, 0); });
    else sendTone(rate, 5, 6500, NoTimestamp, 0);
    if ([event isEqual:@"fallback-time"]) [NSThread sleepForTimeInterval:2.2];
}

static void startup(NSString *event) {
    sendMarker(event, [event hasPrefix:@"fallback"] ? TapRate : 24000);
    nominal = [event isEqual:@"fallback-stop"] ? 0 : 24000;
    if ([event isEqual:@"recover-listener"]) {
        rateChanged(0, NULL);
        nominal = 48000;
    } else if ([event isEqual:@"recover-timer"]) {
        waitForRateRead();
        nominal = 48000;
    }
}

static void transition(NSString *event, UInt32 firstRate) {
    UInt32 rate = firstRate == 48000 ? 24000 : 48000;
    sendTone(firstRate, 50, Pulses, NoTimestamp, 0);
    nominal = rate;
    BOOL fallback = [event hasPrefix:@"fallback"];
    BOOL unchanged = [event isEqual:@"recover-unchanged"];
    if (fallback || [event hasPrefix:@"recover-"]) {
        if (unchanged) nominal = firstRate;
        failRead = YES;
        rateChanged(0, NULL);
        sendMarker(event, fallback || unchanged ? firstRate : rate);
        if (unchanged) {
            rateChanged(0, NULL);
            nominal = rate;
        }
        failRead = [event isEqual:@"fallback-stop"];
        return;
    }
    BOOL timer = [event hasSuffix:@"timer"];
    BOOL transient = [event hasPrefix:@"failed-"];
    if (transient) {
        failRead = YES;
        if (timer) waitForRateRead();
        else rateChanged(0, NULL);
        AudioTimeStamp stale = {.mSampleTime = 0, .mHostTime = 1, .mFlags = kAudioTimeStampSampleHostTimeValid};
        sendTone(rate, 1, 6500, stale, 0);
        if (!timer) {
            failRead = YES;
            rateChanged(0, NULL);
        }
    }
    if (timer) waitForRateRead();
    else rateChanged(0, NULL);
    sendTone(rate, 50, Pulses, NoTimestamp, 0);
    if (transient) {
        nominal = firstRate;
        rateChanged(0, NULL);
        sendTone(firstRate, 50, Pulses, NoTimestamp, 0);
    } else if ([event isEqual:@"misleading"]) {
        UInt32 pairFrames = firstRate / 50, frames = rate / 50;
        AudioTimeStamp pair = {.mSampleTime = firstRate + rate, .mHostTime = [AVAudioTime hostTimeForSeconds:3],
                               .mFlags = kAudioTimeStampSampleHostTimeValid};
        dispatch_sync(ioQueue, ^{ emit(inputBlock, rate, pairFrames, 2, 6500, pair, 0.02); });
        AudioTimeStamp onlySamples = {.mSampleTime = pair.mSampleTime + 2 * pairFrames, .mFlags = kAudioTimeStampSampleTimeValid};
        sendTone(rate, 30, 5500, onlySamples, 0);
        rateChanged(0, NULL);
        onlySamples.mSampleTime += 32 * frames;
        sendTone(rate, 1, 6500, onlySamples, 0);
    } else if ([event isEqual:@"queued-tail"]) {
        finalInput = ^{ emit(inputBlock, rate, rate / 50, 1, 6500, NoTimestamp, 0); };
        nominal = firstRate;
    }
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        assert(argc == 3);
        NSURL *url = [NSURL fileURLWithPath:@(argv[2])];
        NSString *fault = @(argv[1]);
        if ([fault isEqual:@"pause"]) return pauseTest(url);
        NSDate *origin = [NSDate dateWithTimeIntervalSinceNow:30];
        WavWriter *writer = [[WavWriter alloc] initWithURL:url origin:origin error:NULL];
        assert(writer);
        SyntheticCapture *capture = [[SyntheticCapture alloc] initWithWriter:writer];
        assert([capture start:NULL]);
        AudioObjectPropertyListenerBlock staleRate = rateChanged, staleOutput = outputChanged;
        AudioDeviceIOBlock staleInput = inputBlock;
        [capture stop];
        assert(!rateChanged && !outputChanged);

        BOOL up = [fault hasPrefix:@"up-"], down = [fault hasPrefix:@"down-"];
        NSString *event = [fault substringFromIndex:up ? 3 : down ? 5 : 0];
        nominal = up ? 24000 : 48000;
        failRegistration = [event isEqual:@"registration-timer"];
        failRead = !up && !down;
        unsigned before = reads;
        assert([capture start:NULL]);
        assert(reads == before + 1 && !failRead);
        before = reads;
        staleRate(0, NULL);
        staleOutput(0, NULL);
        dispatch_sync(ioQueue, ^{ emit(staleInput, 48000, 960, 1, 4500, NoTimestamp, 0); });
        assert(reads == before);
        if (up || down) transition(event, nominal);
        else startup(event);
        [capture stop];
        assert(!rateChanged && !outputChanged);
        [writer closeAt:NSDate.date];
    }
}
