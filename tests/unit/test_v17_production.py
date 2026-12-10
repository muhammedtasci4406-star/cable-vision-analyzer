from measurement.production import AutoRecorder, Counters, Spec, Verdict, decide


def test_decide_with_guard_band():
    s = Spec.from_nominal(10.0, 0.2)
    assert decide(10.05, 0.05, s) is Verdict.PASS
    assert decide(10.18, 0.05, s) is Verdict.UNCERTAIN      # aralık sınırı kesiyor
    assert decide(10.40, 0.05, s) is Verdict.FAIL
    assert decide(9.70, None, s) is Verdict.FAIL
    assert decide(None, None, s) is Verdict.NO_MM
    assert decide(10.0, 0.1, None) is Verdict.NO_SPEC
    assert Verdict.PASS.label_tr == "GEÇ" and Verdict.FAIL.label_tr == "KAL"


def test_counters_text():
    c = Counters()
    for v in (Verdict.PASS, Verdict.PASS, Verdict.FAIL, Verdict.UNCERTAIN):
        c.add(v)
    assert c.text_tr() == "Toplam 4 · GEÇ 2 · KAL 1 · BELİRSİZ 1 · verim %50.0"


def test_auto_recorder_records_once_per_cable():
    a = AutoRecorder(min_stable=3, window=4, min_gap=2)
    fired = [a.feed(True, s) for s in (True, False, True, False, True, True)]
    assert fired == [False, False, False, False, False, True]      # son 4 karenin 3 tanesi kararlı
    assert not a.feed(False, False)                  # tek boş kare yetmez
    assert [a.feed(True, True) for _ in range(4)] == [False] * 4
    a.feed(False, False), a.feed(False, False)       # kablo çıkarıldı
    assert [a.feed(True, s) for s in (False, False, True, True, True)] == [False, False, False, False, True]
