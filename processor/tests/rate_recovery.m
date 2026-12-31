#import <AVFoundation/AVFoundation.h>
#import <CoreAudio/CoreAudio.h>
#include <assert.h>

static Float64 nominal;
static BOOL failRead, failRegistration;
static unsigned reads;
static AudioObjectPropertyListenerBlock rateChanged, outputChanged;
static dispatch_queue_t ioQueue;
static AudioDeviceIOBlock inputBlock;

static OSStatus readProperty(AudioObjectID device, const AudioObjectPropertyAddress *address,
                             UInt32 n, const void *qualifier, UInt32 *size, void *value) {
    assert(address->mSelector == kAudioDevicePropertyNominalSampleRate);
    assert(*size == sizeof(nominal));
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
        assert(listener == rateChanged);
        rateChanged = nil;
    } else {
        assert(listener == outputChanged);
        outputChanged = nil;
    }
    return noErr;
}

static OSStatus createInput(AudioDeviceIOProcID *proc, AudioObjectID device, dispatch_queue_t queue,
                           AudioDeviceIOBlock block) {
    ioQueue = queue;
    inputBlock = block;
    return noErr;
}

#define AudioObjectGetPropertyData readProperty
#define AudioObjectAddPropertyListenerBlock addListener
#define AudioObjectRemovePropertyListenerBlock removeListener
#define AudioDeviceCreateIOProcIDWithBlock createInput
#define main capture_main
#include "../../capture/main.m"
#undef main

@interface SyntheticCapture : SystemAudioCapture
@end
@implementation SyntheticCapture
- (BOOL)start:(NSError **)error { abort(); }
@end

static void emitTone(AudioDeviceIOBlock input, UInt32 rate) {
    AVAudioFormat *format = [[AVAudioFormat alloc] initStandardFormatWithSampleRate:rate channels:1];
    AVAudioPCMBuffer *pcm = [[AVAudioPCMBuffer alloc] initWithPCMFormat:format frameCapacity:rate];
    pcm.frameLength = rate;
    for (UInt32 i = 0; i < rate; i++) {
        double t = (double)i / rate;
        BOOL voiced = (t >= 0.1 && t < 0.3) || (t >= 0.6 && t < 0.8);
        pcm.floatChannelData[0][i] = voiced ? 0.5 * sin(2 * M_PI * 6500 * t) : 0;
    }
    dispatch_sync(ioQueue, ^{
        AudioTimeStamp time = {0};
        input(&time, pcm.audioBufferList, &time, pcm.mutableAudioBufferList, &time);
    });
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        assert(argc == 3);
        NSURL *url = [NSURL fileURLWithPath:@(argv[2])];
        WavWriter *writer = [[WavWriter alloc] initWithURL:url origin:[NSDate dateWithTimeIntervalSinceNow:30] error:NULL];
        assert(writer);
        SyntheticCapture *capture = [[SyntheticCapture alloc] initWithWriter:writer];
        AVAudioFormat *tap = [[AVAudioFormat alloc] initStandardFormatWithSampleRate:44100 channels:1];
        nominal = 48000;
        assert([capture createIOProcWithFormat:*tap.streamDescription] == noErr);
        [capture watchDefaultOutput];
        AudioObjectPropertyListenerBlock staleRate = rateChanged, staleOutput = outputChanged;
        AudioDeviceIOBlock staleInput = inputBlock;
        [capture stop];
        assert(!rateChanged && !outputChanged);

        failRead = !strcmp(argv[1], "initial");
        failRegistration = !strcmp(argv[1], "registration");
        nominal = failRead ? 24000 : 48000;
        assert([capture createIOProcWithFormat:*tap.streamDescription] == noErr);
        [capture watchDefaultOutput];
        assert(reads == 2 && !failRead);
        nominal = 24000;
        if (!strcmp(argv[1], "change")) {
            failRead = YES;
            rateChanged(0, NULL);
            assert(!failRead);
            emitTone(inputBlock, 48000);
        }
        unsigned before = reads;
        staleRate(0, NULL);
        staleOutput(0, NULL);
        emitTone(staleInput, 48000);
        assert(reads == before);
        NSDate *deadline = [NSDate dateWithTimeIntervalSinceNow:5];
        while (reads == before && deadline.timeIntervalSinceNow > 0)
            [[NSRunLoop mainRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:0.02]];
        assert(reads > before);
        emitTone(inputBlock, 24000);
        [capture stop];
        [writer close];
    }
    return 0;
}
