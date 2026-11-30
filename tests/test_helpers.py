from utils.helpers import clean_text, is_valid_api_key_format, validate_job_description


def test_validate_job_description():
    assert validate_job_description("") is not None
    assert validate_job_description("   ") is not None
    assert "too short" in validate_job_description("Python developer wanted")
    assert validate_job_description("word " * 50) is None
    assert "too long" in validate_job_description("word " * 4000)


def test_api_key_format():
    assert is_valid_api_key_format("sk-" + "a" * 40)
    assert not is_valid_api_key_format(None)
    assert not is_valid_api_key_format("your_openai_api_key_here")
    assert not is_valid_api_key_format("hello")
    assert not is_valid_api_key_format("sk-abc def ghi jkl mno pqr")


def test_clean_text():
    assert clean_text("a   b c\n\n\n\nd  \n e") == "a b c\n\nd\ne"
