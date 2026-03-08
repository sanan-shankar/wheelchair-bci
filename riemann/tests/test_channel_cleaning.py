from riemann_eeg.preprocess import clean_channel_name, clean_channel_names


def test_clean_channel_names_basic():
    assert clean_channel_name("Fc5.") == "FC5"
    assert clean_channel_name("C5..") == "C5"
    assert clean_channel_name(" Cz.. ") == "CZ"
    assert clean_channel_names(["Fc5.", "C3..", "Cpz."]) == ["FC5", "C3", "CPZ"]


def test_duplicate_detection_after_cleaning():
    try:
        clean_channel_names(["C3.", "C3.."])
    except ValueError as e:
        assert "Duplicate channels" in str(e)
    else:
        raise AssertionError("Expected duplicate detection error")
