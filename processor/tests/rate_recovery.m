#import <AVFoundation/AVFoundation.h>
#import <CoreAudio/AudioHardwareTapping.h>
#import <CoreAudio/CoreAudio.h>
#include <assert.h>

enum { Tap = 11, Aggregate = 22, TapRate = 44100 };
static Float64 nominal;
static BOOL failRead, failRegistration, nominalOnly, lastTimed;
static unsigned reads, blocksPerSecond;
static AudioObjectPropertyListenerBlock rateChanged, outputChanged;
static dispatch_queue_t ioQueue;
static AudioDeviceIOBlock inputBlock;
static dispatch_block_t finalInput;
static const AudioDeviceIOProcID InputProc = (AudioDeviceIOProcID)(uintptr_t)1;

static OSStatus readProperty(AudioObjectID device, const AudioObjectPropertyAddress *address,
                             UInt32 n, const void *qualifier, UInt32 *size, void *value) {
    assert(device == Aggregate && address->mSelector == kAudioDevicePropertyNominalSampleRate);
    assert([NSThread isMainThread] && *size == sizeof(nominal));
    reads++;
    if (failRead) {
        failRead = NO;
        return kAudioHardwareUnspecifiedError;
    }
    *(Float64 *)value = nominal;
    return noErr;
}

static OSStatus setListener(AudioObjectID device, const AudioObjectPropertyAddress *address,
                            AudioObjectPropertyListenerBlock listener, BOOL adding) {
    BOOL rate = address->mSelector == kAudioDevicePropertyNominalSampleRate;
    assert(rate ? device == Aggregate : address->mSelector == kAudioHardwarePropertyDefaultSystemOutputDevice);
    if (adding && rate && failRegistration) return kAudioHardwareUnspecifiedError;
    AudioObjectPropertyListenerBlock __strong *slot = rate ? &rateChanged : &outputChanged;
    if (!adding) assert(*slot == listener);
    *slot = adding ? listener : NULL;
    return noErr;
}

static OSStatus createInput(AudioDeviceIOProcID *proc, AudioObjectID device, dispatch_queue_t queue,
                           AudioDeviceIOBlock block) {
    assert(device == Aggregate);
    *proc = InputProc;
    ioQueue = queue;
    inputBlock = block;
    return noErr;
}

static OSStatus stopInput(AudioObjectID device, AudioDeviceIOProcID proc) {
    assert(device == Aggregate && proc == InputProc);
    if (finalInput) dispatch_async(ioQueue, finalInput);
    return noErr;
}

#define AudioDeviceDestroyIOProcID(device, proc) assert((device) == Aggregate && (proc) == InputProc)
#define AudioDeviceStop stopInput
#define AudioObjectGetPropertyData readProperty
#define AudioObjectAddPropertyListenerBlock(dev, addr, queue, block) setListener(dev, addr, block, YES)
#define AudioObjectRemovePropertyListenerBlock(dev, addr, queue, block) setListener(dev, addr, block, NO)
#define AudioDeviceCreateIOProcIDWithBlock createInput
#define AudioHardwareDestroyAggregateDevice(device) assert((device) == Aggregate)
#define AudioHardwareDestroyProcessTap(device) assert((device) == Tap)
#define main capture_main
#include "../../capture/main.m"
#undef main

@interface SyntheticCapture : SystemAudioCapture
@end
@implementation SyntheticCapture
- (BOOL)start:(NSError **)error { abort(); }
- (void)prepare {
    [self setValue:@(Tap) forKey:@"tap"];
    [self setValue:@(Aggregate) forKey:@"aggregate"];
    AVAudioFormat *tap = [[AVAudioFormat alloc] initStandardFormatWithSampleRate:TapRate channels:1];
    assert([self createIOProcWithFormat:*tap.streamDescription] == noErr);
    [self watchDefaultOutput];
}
@end

static dispatch_block_t tone(AudioDeviceIOBlock input, UInt32 rate, int second, UInt32 frame, NSRange blocks, BOOL marker) {
    return ^{
        AVAudioFormat *format = [[AVAudioFormat alloc] initStandardFormatWithSampleRate:TapRate channels:1];
        UInt32 frames = rate / blocksPerSecond;
        AVAudioPCMBuffer *pcm = [[AVAudioPCMBuffer alloc] initWithPCMFormat:format frameCapacity:frames];
        pcm.frameLength = frames;
        AudioTimeStamp now = {0};
        for (NSUInteger n = blocks.location; n < NSMaxRange(blocks); n++) {
            for (UInt32 i = 0; i < frames; i++) {
                double t = (double)(n * frames + i) / rate;
                BOOL voiced = marker || (t >= 0.1 && t < 0.3) || (t >= 0.6 && t < 0.8);
                pcm.floatChannelData[0][i] = voiced ? 0.5 * sin(2 * M_PI * 6500 * t) : 0;
            }
            AudioTimeStamp time = { .mFlags = kAudioTimeStampSampleTimeValid | kAudioTimeStampHostTimeValid,
                .mSampleTime = frame + n * frames, .mHostTime = [AVAudioTime hostTimeForSeconds:1 + second + (double)n / blocksPerSecond] };
            if (n == 12) time.mFlags = kAudioTimeStampHostTimeValid;
            if (nominalOnly || n == 3 || (n + 1 == blocksPerSecond && !lastTimed)) time.mFlags = 0;
            if (n == 20) time.mSampleTime += frames;
            if (n == 12 || n == 20) time.mHostTime += [AVAudioTime hostTimeForSeconds:0.02];
            input(&now, pcm.audioBufferList, &time, pcm.mutableAudioBufferList, &now);
        }
    };
}

static void waitForRateRead(void) {
    unsigned before = reads;
    NSDate *deadline = [NSDate dateWithTimeIntervalSinceNow:5];
    while (reads == before && deadline.timeIntervalSinceNow > 0)
        [[NSRunLoop mainRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:0.02]];
    assert(reads > before);
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        assert(argc == 3);
        NSURL *url = [NSURL fileURLWithPath:@(argv[2])];
        NSString *fault = @(argv[1]);
        NSDate *origin = [fault isEqual:@"initial-untimed"] ? [NSDate date] : [NSDate dateWithTimeIntervalSinceNow:30];
        WavWriter *writer = [[WavWriter alloc] initWithURL:url origin:origin error:NULL];
        assert(writer);
        SyntheticCapture *capture = [[SyntheticCapture alloc] initWithWriter:writer];
        nominal = 48000;
        [capture prepare];
        AudioObjectPropertyListenerBlock staleRate = rateChanged, staleOutput = outputChanged;
        AudioDeviceIOBlock staleInput = inputBlock;
        [capture stop];
        assert(!rateChanged && !outputChanged);

        BOOL initial = [fault hasPrefix:@"initial"], up = [fault hasPrefix:@"up"];
        BOOL stop = [fault hasPrefix:@"stop"], recover = [fault hasSuffix:@"recover"];
        BOOL timer = [fault hasSuffix:@"timer"], tail = [fault containsString:@"tail"];
        BOOL between = timer || [fault hasSuffix:@"listener"];
        BOOL split = tail || between;
        BOOL settle = [fault hasSuffix:@"settle"];
        lastTimed = settle;
        BOOL fallback = [fault isEqual:@"stop-fallback-untimed"];
        nominalOnly = [fault isEqual:@"nominal"] || [fault containsString:@"untimed"] || recover;
        failRead = initial;
        failRegistration = [fault containsString:@"registration"];
        UInt32 firstRate = initial || up ? 24000 : 48000;
        nominal = firstRate;
        unsigned before = reads;
        [capture prepare];
        assert(reads == before + 1 && !failRead);
        blocksPerSecond = between && nominalOnly ? 40 : 50;
        NSRange fullSecond = NSMakeRange(0, blocksPerSecond);
        int second = 0;
        UInt32 frame = 0;
        if (!initial) {
            dispatch_sync(ioQueue, tone(inputBlock, nominal, second++, frame, fullSecond, NO));
            frame += nominal;
        }
        BOOL oldTail = [fault containsString:@"-old"];
        UInt32 changedRate = up || fallback ? 48000 : 24000;
        if (!oldTail) nominal = changedRate;
        if (settle || (!split && !initial && !failRegistration)) {
            failRead = ![fault isEqual:@"nominal"];
            rateChanged(0, NULL);
            assert(!failRead);
        }
        if (split) {
            dispatch_block_t first = tone(inputBlock, nominal, second, frame, NSMakeRange(0, 1), tail);
            if ([fault hasSuffix:@"queued"]) finalInput = first;
            else dispatch_sync(ioQueue, first);
            nominal = changedRate;
            failRead = [fault containsString:@"failed"];
            if (timer) waitForRateRead();
            else if (between || settle || [fault hasSuffix:@"after"]) rateChanged(0, NULL);
            if (between) dispatch_sync(ioQueue, tone(inputBlock, nominal, second, frame, NSMakeRange(1, blocksPerSecond - 1), NO));
            if (settle) {
                [[NSRunLoop mainRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:2.2]];
                nominal = 48000;
            }
        } else {
            dispatch_sync(ioQueue, tone(inputBlock, nominal, second++, frame, fullSecond, NO));
            frame += nominal;
        }
        if (recover || [fault hasSuffix:@"return"]) {
            if (recover) rateChanged(0, NULL);
            nominal = firstRate;
            if (recover) rateChanged(0, NULL);
            nominalOnly = YES;
        }
        before = reads;
        staleRate(0, NULL);
        staleOutput(0, NULL);
        dispatch_sync(ioQueue, tone(staleInput, 48000, 0, 0, fullSecond, NO));
        assert(reads == before);
        if (!stop && !split) {
            waitForRateRead();
            dispatch_sync(ioQueue, tone(inputBlock, nominal, second, frame, fullSecond, NO));
        } else if (stop) failRead = fallback || !nominalOnly;
        [capture stop];
        [writer close];
    }
    return 0;
}
