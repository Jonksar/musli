from granola_et.asr import decide
from granola_et.transcript import MIC, SYSTEM, Segment, chunk, clock, drop_echo, format_lines, letters, merge


def test_mic_echo_of_remote_speaker_is_dropped():
    system = [Segment(10, 14, "Tere, kas sa kuuled mind hästi?", SYSTEM)]
    mic = [Segment(10.3, 14.2, "tere kas sa kuuled mind hästi", MIC), Segment(15, 17, "Jah, kuulen küll.", MIC)]
    assert [s.text for s in drop_echo(mic, system)] == ["Jah, kuulen küll."]


def test_mic_speech_overlapping_different_remote_words_is_kept():
    system = [Segment(10, 14, "Eelarve on kolmkümmend tuhat.", SYSTEM)]
    mic = [Segment(11, 13, "Oota, see on liiga palju.", MIC)]
    assert drop_echo(mic, system) == mic


def test_merge_orders_by_time_and_formats_granola_lines():
    mic = [Segment(65, 70, "Teine  lause.", MIC)]
    system = [Segment(3, 5, "Esimene lause.", SYSTEM)]
    assert format_lines(merge(mic, system)) == [
        "System audio [00:00:03]: Esimene lause.",
        "Microphone [00:01:05]: Teine lause.",
    ]


def test_letters_are_the_same_in_our_lines_and_in_granolas_transcript():
    ours = "Microphone [00:00:01]: Tere, õhtust!\nMicrophone [00:00:04]: Alustame.\nSystem audio [00:00:09]: Jah."
    granolas = "Microphone: Tere, õhtust! Alustame.\n\nSystem audio: Jah."
    assert letters(ours) == letters(granolas) == len("TereõhtustAlustameJah")


def test_clock_handles_hours():
    assert clock(3725.9) == "01:02:05"


def test_chunk_keeps_parts_under_limit_and_loses_nothing():
    lines = [f"Microphone [00:{i // 60:02d}:{i % 60:02d}]: " + "sõna " * 20 for i in range(300)]
    parts = chunk(lines, max_chars=2000)
    assert len(parts) > 1
    assert all(len(p) <= 2000 for p in parts)
    assert "\n".join(parts).split("\n") == lines


def test_chunk_never_splits_lines_with_the_same_time():
    lines = [f"Microphone [00:00:{i // 3:02d}]: " + "x" * 50 for i in range(60)]
    for a, b in zip(parts := chunk(lines, max_chars=500), parts[1:]):
        assert a.split("\n")[-1][12:20] != b.split("\n")[0][12:20]


def test_language_decision_needs_a_confident_estonian_majority():
    assert decide([("et", 0.9), ("et", 0.8), ("en", 0.9)]) == "et"
    assert decide([("et", 0.9), ("en", 0.9), ("en", 0.9)]) == "other"
    assert decide([("et", 0.3), ("et", 0.4)]) == "other"
    assert decide([]) == "other"
