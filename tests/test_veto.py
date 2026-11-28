from video_agent.screening.veto import VetoScreener, apply_veto, vetoes


def det(name, conf, box):
    return {"class": name, "confidence": conf, "box": box}


def test_gun_on_a_recognised_object_is_vetoed():
    dets = [det("gun", 0.9, [10, 10, 110, 60])]
    broad = [det("Airplane", 0.8, [8, 8, 112, 62])]
    assert apply_veto(dets, broad, confidence=0.5, iou=0.5) == []


def test_gun_on_a_person_or_a_weapon_is_kept():
    dets = [det("gun", 0.9, [10, 10, 110, 60])]
    for name in ("Person", "Human hand", "Handgun", "Jacket"):
        broad = [det(name, 0.9, [10, 10, 110, 60])]
        assert apply_veto(dets, broad, confidence=0.5, iou=0.5) == dets, name


def test_weak_or_distant_objects_do_not_veto():
    dets = [det("gun", 0.9, [10, 10, 110, 60])]
    assert apply_veto(dets, [det("Camera", 0.3, [10, 10, 110, 60])], confidence=0.5, iou=0.5) == dets
    assert apply_veto(dets, [det("Camera", 0.9, [300, 300, 400, 400])], confidence=0.5, iou=0.5) == dets


def test_person_boxes_are_never_vetoed():
    dets = [det("person", 0.9, [10, 10, 110, 60])]
    assert apply_veto(dets, [det("Airplane", 0.9, [10, 10, 110, 60])], confidence=0.5, iou=0.5) == dets
    assert vetoes("Airplane") and not vetoes("Human face")


def test_wrapper_applies_the_veto_and_records_it_in_the_version():
    class Fake:
        version = "m@1"

        def __init__(self, out):
            self.out = out

        def screen(self, paths):
            return [list(self.out) for _ in paths]

    primary = Fake([det("gun", 0.9, [10, 10, 110, 60]), det("person", 0.9, [0, 0, 200, 200])])
    broad = Fake([det("Camera", 0.9, [10, 10, 110, 60])])
    v = VetoScreener(primary, "unused", broad=broad)
    out = v.screen(["a.jpg"])
    assert [d["class"] for d in out[0]] == ["person"]
    assert "veto" in v.version and "m@1" in v.version
