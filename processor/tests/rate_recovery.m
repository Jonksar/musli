#import <AVFoundation/AVFoundation.h>
#import <CoreAudio/AudioHardwareTapping.h>
#import <CoreAudio/CoreAudio.h>
#include <assert.h>

enum { Tap = 11, Aggregate = 22, TapRate = 44100 };
static Float64 nominal;
static BOOL failRead, failRegistration, nominalOnly;
static unsigned reads;
static AudioObjectPropertyListenerBlock rateChanged, outputChanged;
static dispatch_queue_t ioQueue;
static AudioDeviceIOBlock inputBlock;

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

static OSStatus addListener(AudioObjectID device, const AudioObjectPropertyAddress *address,
                            dispatch_queue_t queue, AudioObjectPropertyListenerBlock listener) {
    if (address->mSelector == kAudioDevicePropertyNominalSampleRate) {
        assert(device == Aggregate);
        if (failRegistration) return kAudioHardwareUnspecifiedError;
        rateChanged = listener;
    } else {
        assert(address->mSelector == kAudioHardwarePropertyDefaultSystemOutputDevice);
        outputChanged = listener;
    }
    return noErr;
}

static OSStatus removeListener(AudioObjectID device, const AudioObjectPropertyAddress *address,
                               dispatch_queue_t queue, AudioObjectPropertyListenerBlock listener) {
    if (address->mSelector == kAudioDevicePropertyNominalSampleRate) {
        assert(device == Aggregate && listener == rateChanged);
        rateChanged = nil;
    } else {
        assert(listener == outputChanged);
        outputChanged = nil;
    }
    return noErr;
}

static OSStatus createInput(AudioDeviceIOProcID *proc, AudioObjectID device, dispatch_queue_t queue,
                           AudioDeviceIOBlock block) {
    assert(device == Aggregate);
    ioQueue = queue;
    inputBlock = block;
    return noErr;
}

#define AudioObjectGetPropertyData readProperty
#define AudioObjectAddPropertyListenerBlock addListener
#define AudioObjectRemovePropertyListenerBlock removeListener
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

static void emitTone(AudioDeviceIOBlock input, UInt32 rate, int second, UInt32 frame) {
    AVAudioFormat *format = [[AVAudioFormat alloc] initStandardFormatWithSampleRate:rate channels:1];
    UInt32 frames = rate / 50;
    AVAudioPCMBuffer *pcm = [[AVAudioPCMBuffer alloc] initWithPCMFormat:format frameCapacity:frames];
    pcm.frameLength = frames;
    dispatch_sync(ioQueue, ^{
        AudioTimeStamp now = {0};
        for (UInt32 n = 0; n < 50; n++) {
            for (UInt32 i = 0; i < frames; i++) {
                double t = (double)(n * frames + i) / rate;
                BOOL voiced = (t >= 0.1 && t < 0.3) || (t >= 0.6 && t < 0.8);
                pcm.floatChannelData[0][i] = voiced ? 0.5 * sin(2 * M_PI * 6500 * t) : 0;
            }
            AudioTimeStamp time = { .mFlags = kAudioTimeStampSampleTimeValid | kAudioTimeStampHostTimeValid,
                .mSampleTime = frame + n * frames, .mHostTime = [AVAudioTime hostTimeForSeconds:1 + second + n * 0.02] };
            if (n == 12) time.mFlags = kAudioTimeStampHostTimeValid;
            if (nominalOnly || n == 3 || n == 49) time.mFlags = 0;
            if (n == 20) time.mSampleTime += frames;
            if (n == 12 || n == 20) time.mHostTime += [AVAudioTime hostTimeForSeconds:0.02];
            input(&now, pcm.audioBufferList, &time, pcm.mutableAudioBufferList, &now);
        }
    });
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
        BOOL stop = [fault hasPrefix:@"stop"], returning = [fault hasSuffix:@"return"];
        BOOL fallback = [fault isEqual:@"stop-fallback-untimed"];
        nominalOnly = [fault isEqual:@"nominal"] || [fault hasSuffix:@"untimed"];
        failRead = initial;
        failRegistration = [fault hasPrefix:@"registration"];
        nominal = initial || up ? 24000 : 48000;
        [capture prepare];
        assert(reads == 2 && !failRead);
        int second = 0;
        UInt32 frame = 0;
        if (!initial) {
            emitTone(inputBlock, nominal, second++, frame);
            frame += nominal;
        }
        nominal = up || fallback ? 48000 : 24000;
        if (!initial && !failRegistration) {
            failRead = ![fault isEqual:@"nominal"];
            rateChanged(0, NULL);
            assert(!failRead);
        }
        if (!(failRegistration && nominalOnly)) {
            emitTone(inputBlock, nominal, second++, frame);
            frame += nominal;
        }
        if (returning) {
            nominal = 48000;
            nominalOnly = YES;
        }
        unsigned before = reads;
        staleRate(0, NULL);
        staleOutput(0, NULL);
        emitTone(staleInput, 48000, 0, 0);
        assert(reads == before);
        if (!stop) {
            NSDate *deadline = [NSDate dateWithTimeIntervalSinceNow:5];
            while (reads == before && deadline.timeIntervalSinceNow > 0)
                [[NSRunLoop mainRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:0.02]];
            assert(reads > before);
            emitTone(inputBlock, nominal, second, frame);
        } else failRead = fallback || !nominalOnly;
        [capture stop];
        [writer close];
    }
    return 0;
}
