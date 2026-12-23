"""Optional runtime patch for training Gemma 3 (text-only data) with HF transformers.

Gemma3ForConditionalGeneration raises "`token_type_ids` is required as a model input when
training". token_type_ids only add a bidirectional mask over image tokens; our data has no
images, so an all-text batch gives the same causal mask whether or not token_type_ids is passed.
This patch turns the check off when token_type_ids is None. Enabled only with QUIZ_GEMMA3_PATCH=1
(run_grpo.sh passes it through; PYTHONPATH must contain this directory).
"""
import os

if os.environ.get("QUIZ_GEMMA3_PATCH") == "1":
    try:
        import transformers.models.gemma3.modeling_gemma3 as _m

        _orig = _m.create_causal_mask_mapping

        def _patched(*args, **kwargs):
            if kwargs.get("token_type_ids") is None:
                kwargs["is_training"] = False
            return _orig(*args, **kwargs)

        _m.create_causal_mask_mapping = _patched
    except Exception as e:  # never break unrelated processes
        print("quiz sitecustomize: gemma3 patch not applied:", repr(e))
