#import <AVFoundation/AVFoundation.h>
#import <CoreAudio/AudioHardwareTapping.h>
#import <CoreAudio/CoreAudio.h>
#include <assert.h>

enum { Tap = 11, Aggregate = 22, TapRate = 44100 };
static Float64 nominal = 48000, blocksPerSecond = 50;
static BOOL failRead, failRegistration, nominalOnly, lastTimed, sampleGap;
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
static dispatch_block_t tone(AudioDeviceIOBlock input, UInt32 rate, int second, UInt32 frame, NSRange blocks, BOOL marker) {
    return ^{
        AVAudioFormat *format = [[AVAudioFormat alloc] initStandardFormatWithSampleRate:mic ? rate : TapRate channels:1];
        UInt32 frames = llround(rate / blocksPerSecond);
        AVAudioPCMBuffer *pcm = [[AVAudioPCMBuffer alloc] initWithPCMFormat:format frameCapacity:frames];
        pcm.frameLength = frames;
        for (NSUInteger n = blocks.location; n < NSMaxRange(blocks); n++) {
            double hz = !input && second ? 4500 : mic && n ? 5500 : 6500;
            for (UInt32 i = 0; i < frames; i++) {
                double t = (double)(n * frames + i) / rate;
                BOOL voiced = marker || (t >= 0.1 && t < 0.3) || (t >= 0.6 && t < 0.8);
                pcm.floatChannelData[0][i] = voiced ? 0.5 * sin(2 * M_PI * hz * t) : 0;
            }
            AudioTimeStamp now = {0}, time = { .mFlags = kAudioTimeStampSampleTimeValid | kAudioTimeStampHostTimeValid,
                .mSampleTime = frame + n * frames, .mHostTime = [AVAudioTime hostTimeForSeconds:1 + second + (double)n / blocksPerSecond] };
            if (n == 12) time.mFlags = kAudioTimeStampHostTimeValid;
            if (nominalOnly || n == 3 || (n + 1 == blocksPerSecond && !lastTimed)) time.mFlags = 0;
            if (n == 20) time.mSampleTime += frames;
            if (n == 12 || n == 20) time.mHostTime += [AVAudioTime hostTimeForSeconds:0.02];
            if (sampleGap) time = (AudioTimeStamp){.mFlags = kAudioTimeStampSampleTimeValid, .mSampleTime = frame + (n + second) * frames};
            [mic append:pcm inputTime:NULL];
            if (input) input(&now, pcm.audioBufferList, &time, pcm.mutableAudioBufferList, &now);
        }
    };
}

static void waitForRateRead(void) {
    unsigned before = reads;
    for (int i = 0; i < 250 && reads == before; i++)
        [[NSRunLoop mainRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:0.02]];
    assert(reads > before);
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        assert(argc == 3);
        NSURL *url = [NSURL fileURLWithPath:@(argv[2])];
        NSString *fault = @(argv[1]);
        if ([fault isEqual:@"pause"]) {
            Session *session = [[SyntheticSession alloc] initWithQueue:url error:NULL];
            mic = [session valueForKey:@"mic"];
            for (int pass = 0; pass < 2; pass++) {
                nominal = 24000;
                failRead = YES;
                [session resume];
                tone(nil, nominal, pass, 0, NSMakeRange(0, 1), YES)();
                nominalOnly = pass;
                finalInput = tone(inputBlock, nominal, 0, 0, NSMakeRange(0, 2), YES);
                micStopped = dispatch_semaphore_create(0);
                dispatch_async([session valueForKeyPath:@"system.queue"], ^{
                    assert(!dispatch_semaphore_wait(micStopped, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC)));
                    if (pass) [NSThread sleepForTimeInterval:1.1];
                });
                fprintf(stderr, "%.6f %.6f\n", -session.started.timeIntervalSinceNow, NSDate.date.timeIntervalSince1970);
                if (pass) return [session finalizeWithReason:@"test"] ? 0 : 1;
                [session pause];
                [NSThread sleepUntilDate:[session.started dateByAddingTimeInterval:0.8]];
            }
        }
        NSDate *origin = [fault isEqual:@"initial-untimed"] ? [NSDate date] : [NSDate dateWithTimeIntervalSinceNow:30];
        WavWriter *writer = [[WavWriter alloc] initWithURL:url origin:origin error:NULL];
        assert(writer);
        SyntheticCapture *capture = [[SyntheticCapture alloc] initWithWriter:writer];
        assert([capture start:NULL]);
        AudioObjectPropertyListenerBlock staleRate = rateChanged, staleOutput = outputChanged;
        AudioDeviceIOBlock staleInput = inputBlock;
        [capture stop];
        assert(!rateChanged && !outputChanged);

        BOOL initial = [fault containsString:@"initial"], up = [fault hasPrefix:@"up"];
        BOOL stop = [fault hasPrefix:@"stop"], recover = [fault hasSuffix:@"recover"], returning = [fault containsString:@"return"];
        BOOL timer = [fault hasSuffix:@"timer"], tail = [fault containsString:@"tail"];
        BOOL group = [fault hasSuffix:@"group"], gap = [fault containsString:@"gap"], stale = [fault containsString:@"tail-stale"];
        BOOL between = timer || [fault hasSuffix:@"listener"], split = tail || between;
        BOOL settle = [fault hasSuffix:@"settle"], reset = [fault hasSuffix:@"reset"];
        BOOL boundary = (reset && !initial) || [fault hasSuffix:@"boundary"];
        BOOL timeout = [fault hasSuffix:@"timeout"], bytes = [fault hasSuffix:@"bytes"];
        sampleGap = [fault containsString:@"sample"];
        lastTimed = settle || boundary;
        nominalOnly = [fault isEqual:@"nominal"] || [fault containsString:@"untimed"] || recover;
        failRegistration = [fault containsString:@"registration"];
        UInt32 firstRate = nominal = up || initial ? 24000 : 48000, before = reads;
        failRead = initial;
        assert([capture start:NULL]);
        assert(reads == before + 1 && !failRead);
        blocksPerSecond = between && nominalOnly ? 40 : 50;
        UInt32 second = !initial, frame = initial || reset ? 0 : firstRate;
        if (!initial) dispatch_sync(ioQueue, tone(inputBlock, nominal, 0, 0, NSMakeRange(0, blocksPerSecond - boundary), NO));
        if (boundary) {
            failRead = YES;
            rateChanged(0, NULL);
            dispatch_sync(ioQueue, tone(inputBlock, nominal, 0, 0, NSMakeRange(49, 1), YES));
            if (reset) blocksPerSecond = up ? 100 : 25;
        }
        NSRange fullSecond = NSMakeRange(0, blocksPerSecond);
        UInt32 changedRate = up || [fault containsString:@"fallback"] ? 48000 : 24000;
        if (![fault containsString:@"-old"]) nominal = changedRate;
        if (gap || settle || timeout || bytes || (!split && !initial && !failRegistration && !reset)) {
            failRead = !boundary && ![fault isEqual:@"nominal"];
            rateChanged(0, NULL);
            assert(!failRead);
        }
        if (split) {
            if (initial || group || gap) {
                blocksPerSecond = group ? firstRate / 720. : initial ? 10 : 50;
                nominalOnly = !reset;
                dispatch_sync(ioQueue, tone(inputBlock, initial ? nominal : firstRate, 0, 0, NSMakeRange(0, 1), YES));
                if (initial && !reset) blocksPerSecond = 100;
                if (group) { rateChanged(0, NULL); blocksPerSecond = nominal / 720.; }
                nominalOnly = !reset && !group && ![fault containsString:@"pair"];
            }
            NSUInteger count = [fault containsString:@"pair"] ? 2 : 1;
            dispatch_block_t first = tone(inputBlock, nominal, second, frame, NSMakeRange(0, bytes ? (gap ? 2200 : 1093) : count), tail);
            if ([fault hasSuffix:@"queued"]) finalInput = first;
            else dispatch_sync(ioQueue, first);
            nominal = [fault containsString:@"stale"] ? firstRate : timeout ? 0 : changedRate;
            if ([fault hasSuffix:@"stale-listener"]) { waitForRateRead(); nominal = changedRate; }
            BOOL failed = failRead = [fault containsString:@"failed"];
            if (timer || [fault hasSuffix:@"stale"]) waitForRateRead();
            else if (between || settle || [fault hasSuffix:@"after"]) rateChanged(0, NULL);
            if ([fault containsString:@"continuation"] || returning || (stale && failed)) nominalOnly = YES;
            if (returning) blocksPerSecond = up ? 25 : 100;
            NSUInteger length = returning && !failed ? blocksPerSecond : tail ? 1 : blocksPerSecond - count;
            if (between || group || stale)
                dispatch_sync(ioQueue, tone(inputBlock, returning ? firstRate : changedRate, second, frame, NSMakeRange(count, length), tail));
            if (stale && failed) rateChanged(0, NULL);
            if (settle || timeout) [[NSRunLoop mainRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:2.2]];
            nominal = settle || returning ? firstRate : changedRate;
        } else {
            dispatch_sync(ioQueue, tone(inputBlock, nominal, second++, frame, fullSecond, NO));
            frame += nominal;
            if (recover) rateChanged(0, NULL);
            if (recover || returning) nominal = firstRate;
            if (recover) rateChanged(0, NULL);
            if (returning) nominalOnly = YES;
        }
        before = reads;
        staleRate(0, NULL);
        staleOutput(0, NULL);
        dispatch_sync(ioQueue, tone(staleInput, 48000, 0, 0, fullSecond, NO));
        assert(reads == before);
        if (!stop && !split && !boundary) {
            waitForRateRead();
            dispatch_sync(ioQueue, tone(inputBlock, nominal, second, frame, fullSecond, NO));
        } else if (stop || (tail && between && !stale && !gap)) failRead = [fault containsString:@"fallback"] || !nominalOnly;
        [capture stop];
        [writer closeAt:NSDate.date];
    }
}
