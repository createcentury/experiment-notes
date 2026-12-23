import pytest
from reward_fn import compute_score, normalize_answer, answer_forms, parse_response

GT = "パンデミック"


def score(resp, gt=GT, ratio=0.4, alpha=1.0, beta=0.5, **extra):
    info = {"ratio": ratio, **extra}
    return compute_score("x", resp, gt, info, alpha=alpha, beta=beta)


def ans(a): return f"<think>考える</think><answer>{a}</answer>"


@pytest.mark.parametrize("ratio", [0.2, 0.4, 0.6, 0.8, 1.0])
def test_correct_reward_with_speed_bonus(ratio):
    assert score(ans(GT), ratio=ratio)["score"] == pytest.approx(1.0 + 1.0 * (1.0 - ratio))


def test_no_speed_bonus_when_alpha_zero():
    assert score(ans(GT), ratio=0.2, alpha=0.0)["score"] == 1.0


def test_wrong_answer_is_minus_beta():
    for beta in (0.5, 1.5):
        assert score(ans("アウトブレイク"), beta=beta)["score"] == -beta


def test_abstain_is_zero_and_flags():
    r = score(ans("ABSTAIN"))
    assert r["score"] == 0.0 and r["abstain"] == 1.0 and r["answered"] == 0.0 and r["format_ok"] == 1.0
    assert score("<answer> abstain </answer>")["abstain"] == 1.0
    assert score("<answer>ABSTAIN。</answer>")["abstain"] == 1.0


@pytest.mark.parametrize("resp", ["パンデミック", "", "<answer></answer>", "<answer>  </answer>",
                                  "<answer>A</answer><answer>B</answer>", "<answer>パンデミック"])
def test_format_violations(resp):
    r = score(resp)
    assert r["score"] == -0.5 and r["format_ok"] == 0.0 and r["answered"] == 0.0


def test_answer_inside_think_is_ignored():
    assert score("<think>候補 <answer>パンデミック</answer></think>")["format_ok"] == 0.0
    assert score("<think>x <answer>A</answer></think><answer>パンデミック</answer>")["correct"] == 1.0


def test_two_answers_cannot_hedge():
    assert score("<answer>パンデミック</answer><answer>アウトブレイク</answer>")["score"] == -0.5


def test_paren_hedge_is_not_accepted():
    assert score(ans("アウトブレイク(パンデミック)"))["correct"] == 0.0
    assert score(ans("パンデミック(世界的流行)"))["correct"] == 1.0


@pytest.mark.parametrize("pred,gold", [
    ("パンデミック", "ぱんでみっく"), ("ＡＢＣ", "abc"), ("１９６４年", "1964年"),
    ("織田 信長", "織田信長"), ("「東京」", "東京"), ("東京都（とうきょうと）", "東京都"),
    ("とうきょうと", "東京都（とうきょうと）"), ("ジョン・レノン", "ジョンレノン"),
])
def test_notation_variants(pred, gold):
    assert score(ans(pred), gt=gold)["correct"] == 1.0


def test_aliases_from_extra_info():
    assert score(ans("バルセロナ"), gt="FCバルセロナ", answers=["FCバルセロナ", "バルセロナ"])["correct"] == 1.0
    assert score(ans("レアル"), gt="FCバルセロナ", answers=["FCバルセロナ", "バルセロナ"])["correct"] == 0.0


def test_normalization_functions():
    assert normalize_answer("カタカナ ・ひらがな") == "かたかなひらがな"
    assert answer_forms("東京（とうきょう）") >= {"東京", "とうきょう"}
    assert parse_response("<answer>x</answer>") == ("ok", "x")
    assert parse_response("<answer>x</answer>", require_think=True) == ("format", None)


def test_env_configuration(monkeypatch):
    monkeypatch.setenv("QUIZ_ALPHA", "2.0"); monkeypatch.setenv("QUIZ_BETA", "1.5")
    monkeypatch.setenv("QUIZ_FORMAT_PENALTY", "0.25")
    assert compute_score("x", ans(GT), GT, {"ratio": 0.5})["score"] == pytest.approx(1.0 + 2.0 * 0.5)
    assert compute_score("x", ans("違う"), GT, {"ratio": 0.5})["score"] == -1.5
    assert compute_score("x", "", GT, {"ratio": 0.5})["score"] == -0.25


def test_missing_ratio_defaults_to_one():
    assert compute_score("x", ans(GT), GT, None, alpha=1.0, beta=0.5)["score"] == 1.0


@pytest.mark.parametrize("alpha,beta,ratio", [(0.0, 0.5, 1.0), (1.0, 0.5, 0.2), (0.0, 1.5, 0.6)])
def test_break_even_confidence(alpha, beta, ratio):
    """Answering beats abstaining iff p > beta / (1 + alpha(1-ratio) + beta); at the threshold E[reward] = 0."""
    gain, loss = 1.0 + alpha * (1.0 - ratio), beta
    p_star = loss / (gain + loss)
    assert p_star * score(ans(GT), ratio=ratio, alpha=alpha, beta=beta)["score"] + \
        (1 - p_star) * score(ans("違う"), ratio=ratio, alpha=alpha, beta=beta)["score"] == pytest.approx(0.0)
