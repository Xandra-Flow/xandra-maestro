#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
  xandra_worker.py — v14.0
  Clean Trilingual Stage 2: 150,000 → 166,000 (16,000 steps over base_150k.pt)
================================================================================

تغييرات v14.0 عن v13.3 (6 تحسينات جوهرية — المرحلة الثلاثية اللغوية):

  1) مصدر البيانات: clean_mixture_v2_1/ (41 ملف، 20,164 سجل، فئتان)
     → trilingual_sft_28k/ (54 ملف، ~27,000 سجل، ثلاث لغات + ثلاث فئات).
     التحقق من مستودع HF (verify_trilingual_hf.py — 5,000 سجل):
       • اللغات: EN 48.6% / AR 35.0% / RU 16.4%
       • المجالات: knowledge 64.6% / dialogue 20.7% / translation 14.7%
       • المصادر: cidar, alpaca-cleaned, openhermes-2.5, oasst2/{en,ru,ar},
                  opus100/{en-ru, ar-en}, aya/ar, personality_seed
       • جودة RU: 3.3% فقط "ملوّثة" وكلها أسماء تقنية (Python/docker/VMware)
         — لا تلوّث فعلي. ChatML سليم 100%، لا باغ Q الفارغة.

  2) ثلاث فئات بدل اثنتين: {knowledge, dialogue, translation} (بدل
     {dialogue, translation}). load_clean_mixture يبني فهارس ثلاثية:
     CLEAN_LANG_CATEGORY_INDEX[language][category] = [idx, ...]

  3) Stratified Sampling مزدوج (لغوي × مجالي) في get_batch:
       • لغوي: AR 40% / EN 35% / RU 25% (مستهدف التدريب — يعوّض نقص RU
         الكمي 16.4% → 25% ثابت في كل دفعة)
       • مجالي: knowledge 50% / dialogue 30% / translation 20%
       • تحقيق: 27,000 × 0.40 × 0.50 = 5,400 عينة AR-knowledge متاحة
         (نسبة للسجل الكلي ~10,530 AR) — وفيرة لا تُستنزف.

  4) توجيه الفضاءات المعرفية (manifolds) المحدّث:
       • knowledge    → 0 (موسوعي) أو 3 (تطبيقي) بالتبادل
       • dialogue     → 1 (حوار مفتوح) أو 2 (حوار موجّه) بالتبادل
       • translation  → 0 (ترجمة صرفة) أو 1 (ترجمة مع سياق) بالتبادل
     (v13.3 كان: translation→{0,3}, dialogue→{1,2} فقط؛ أضفنا knowledge
     واستبعنا routing 2/3 من translation لتجنّب تسرّب الترجمة لفضاء موسوعي.)

  5) المعاملات: TARGET_STEP 156,000 → 166,000 (+10,000 خطوة لاستيعاب
     الكوربوس الأكبر 27k بدل 20k ≈ 6,000 → 10,000 للحفاظ على كثافة 2 Epoch).
     SAVE_EVERY 1,500 → 2,000 (8 checkpoints بدل 4 — تخزين أكثر أمانًا).
     TELEMETRY_EVERY 250 → 250 (يبقى)، LATEST_UPDATE_EVERY يُعاد حسابه
     تلقائيًا = 2 × SAVE_EVERY = 4,000.

  6) مراقبة التوزيع: قياس دوري لنسبة AR/EN/RU الفعلية في آخر 250 دفعة
     عبر LANG_EMA (alpha=0.3) وإصدار تحذير إن انحرفت عن المستهدف ±5%.
     هذا يضمن أن Stratified Sampling يعمل فعلاً ولا ينحرف بفعل randomness.

الدليل التجريبي الموروث من v13.3 (smoke_test_graft.py — ناجح 100%):
  • grafting path: Missing=0, Unexpected=0, 148 tensors transferred
  • routing gates: std ≈ 0.020 (He init سليم) عبر 8 blocks
  • forward pass AR/EN/RU: logits.std ∈ {2.31, 2.81, 3.33}، unique tokens 4–7/7

الهدف:
  تدريب XandraHEPL وحدها (165.7M — 4 فضاءات معرفية) لمدة 10,000 خطوة
  (150,000 → 166,000) فوق base_150k.pt، دون Memory B أو LDR.
  step += 1 ← 10,000 تحديث AdamW فعلي (≈1.48 Epochs على 27,000 سجل).

مصدر البيانات الحصري:
  smart-force/xandra-sft-corpus::trilingual_sft_28k/
  54 ملف parquet — ~27,000 سجل — ثلاثي اللغة (AR/EN/RU) والفئة (knowledge/
  dialogue/translation).

الخسارة:
  loss = (l_sft_resp + 0.01 * l_bal + 0.05 * l_gate) / GRAD_ACCUM_STEPS
"""

import os
import sys
import json
import time
import math
import shutil
import random
import warnings
import traceback
from datetime import datetime, timezone, timedelta

warnings.filterwarnings('ignore', category=FutureWarning)

# ──────────────────────────────────────────────────────────────────────────────
# الواردات البرمجية
# ──────────────────────────────────────────────────────────────────────────────
import torch
import torch.nn as nn
import torch.nn.functional as F


def install(package):
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])


for _pkg in ["huggingface_hub", "transformers", "pandas", "pyarrow"]:
    try:
        __import__(_pkg)
    except ImportError:
        install(_pkg)

# v13.3: تعطيل أشرطة تقدّم HuggingFace قبل استيراد huggingface_hub
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

from huggingface_hub import hf_hub_download, upload_file, HfApi
from transformers import AutoTokenizer

# ──────────────────────────────────────────────────────────────────────────────
# الإعدادات العامة والحقن من المايسترو
# ──────────────────────────────────────────────────────────────────────────────
KAGGLE_USERNAME = "__KAGGLE_USERNAME_VALUE__"
INJECTED_HF_TOKEN = "__HF_TOKEN_VALUE__"
INJECTED_HF_REPO = "__HF_REPO_VALUE__"

_PLACEHOLDER_TOK = "__HF_TOKEN_" + "VALUE__"
_PLACEHOLDER_REPO = "__HF_REPO_" + "VALUE__"

_raw_tok = (
    INJECTED_HF_TOKEN
    if INJECTED_HF_TOKEN not in (_PLACEHOLDER_TOK, "", None)
    else os.environ.get("HF_TOKEN", "")
)
HF_TOKEN = str(_raw_tok).strip()
if not HF_TOKEN:
    try:
        from kaggle_secrets import UserSecretsClient
        HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN").strip()
    except Exception:
        pass
if not HF_TOKEN:
    raise RuntimeError("❌ HF_TOKEN فارغ في كل من الحقن و Kaggle Secrets.")
os.environ["HF_TOKEN"] = HF_TOKEN

HF_REPO = (
    INJECTED_HF_REPO
    if INJECTED_HF_REPO not in (_PLACEHOLDER_REPO, "", None)
    else os.environ.get("HF_REPO", "smart-force/xandra-training-state")
)
HEPL_REPO = "smart-force/xandra-core-private"

SESSION_START_TIME = time.time()
SESSION_STARTED_AT = datetime.now(timezone.utc).isoformat()
STARTUP_LOG = []

# ──────────────────────────────────────────────────────────────────────────────
# المعاملات المعتمدة — v13.3
# ──────────────────────────────────────────────────────────────────────────────
VOCAB_SIZE       = 151646
MODEL_DIM        = 512
N_LAYERS         = 8
N_HEADS          = 8
N_KV_HEADS       = 2
MAX_LEN          = 512

BATCH_SIZE       = 2          # لكل GPU — يتضاعف إلى 4 على T4 ×2
GRAD_ACCUM_STEPS = 4          # Effective Batch Size = 2 × 2 GPUs × 4 = 16
PREFETCH_BATCHES = 2

START_STEP       = 150_000
TARGET_STEP      = 166_000          # v14.0: 156k → 166k (+10k لاستيعاب كوربوس 27k)
WARMUP_STEPS     = 150
SAVE_EVERY       = 2_000            # v14.0: 1,500 → 2,000 (8 checkpoints بدل 4)
TELEMETRY_EVERY  = 250
LATEST_UPDATE_EVERY = 2 * SAVE_EVERY   # v13.2: تحديث latest.pt كل حفظين (= 4,000)

LR_PEAK          = 3.0e-5
LR_WARMUP_START  = 1.0e-6
LR_FLOOR         = 3.0e-6

ALPHA_L_BAL      = 0.01
BETA_L_GATE      = 0.05
GAMMA_L_KL       = 0.0        # لا L_KL في هذه الجولة

TRAINING_STAGE   = "stage2_clean_trilingual"   # v14.0: clean_recovery → clean_trilingual
USE_MIXED_PRECISION = True
USE_GRADIENT_CHECKPOINTING = False    # v13.2: تعطيل GC على T4
USE_TORCH_COMPILE = False

# Qwen2.5 tokenizer — تُحقَّق بعد التحميل
IM_START_ID = 151644
IM_END_ID   = 151645
PAD_ID      = 151643

# عتبات المراقبة الثلاثية
ENTROPY_MIN = 0.85
ENTROPY_MAX = 1.45
GINI_MAX    = 0.40
DRIFT_MAX   = 0.15

M_REAL_NORM_MIN_RATIO = 0.30
MAX_TIME_MINUTES = 570

# v13.2: إعدادات EMA للمراقبة
EMA_ALPHA = 0.3
LOCK_HEARTBEAT_TIMEOUT_MIN = 30
LOCK_LOCKED_AT_TIMEOUT_HOUR = 1

WORKER_ID = f"kaggle-{KAGGLE_USERNAME}"

# ──────────────────────────────────────────────────────────────────────────────
# Helpers أساسية
# ──────────────────────────────────────────────────────────────────────────────
def log_step(msg):
    ts = datetime.now().strftime('%H:%M:%S')
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    STARTUP_LOG.append(line)


def _is_stale(lock, heartbeat_timeout_min=LOCK_HEARTBEAT_TIMEOUT_MIN,
              locked_timeout_hour=LOCK_LOCKED_AT_TIMEOUT_HOUR):
    """
    v13.2: قفل "قديم" iff last_heartbeat قديم (>30m) AND locked_at قديم (>1h).
    """
    locked_at = lock.get('locked_at')
    last_hb = lock.get('last_heartbeat') or locked_at
    if not locked_at:
        return True
    try:
        lt = datetime.fromisoformat(str(locked_at).replace('Z', '+00:00'))
        ht = datetime.fromisoformat(str(last_hb).replace('Z', '+00:00'))
    except Exception:
        return True
    now = datetime.now(timezone.utc)
    return (
        (now - ht) > timedelta(minutes=heartbeat_timeout_min)
        and (now - lt) > timedelta(hours=locked_timeout_hour)
    )


def acquire_lock():
    """
    طلب قفل التدريب — يمنع تشغيل عاملين في آن واحد.
    v13.2: يعتمد على _is_stale(heartbeat+locked_at) بدل locked_at وحده.
    """
    try:
        state = load_state()
        lock = state.get('training_lock', {})
        if lock.get('is_locked'):
            locked_by = lock.get('locked_by', '') or lock.get('worker_id', '')
            locked_at = lock.get('locked_at')

            locked_username = locked_by
            for prefix in ('maestro-', 'kaggle-'):
                if locked_by.startswith(prefix):
                    locked_username = locked_by[len(prefix):]
                    break

            my_username = KAGGLE_USERNAME
            for prefix in ('maestro-', 'kaggle-'):
                if my_username.startswith(prefix):
                    my_username = my_username[len(prefix):]
                    break

            if locked_username == my_username and locked_username:
                log_step(f"ℹ️ هذا الحساب ({my_username}) يحمل القفل بالفعل — متابعة")
            else:
                if not _is_stale(lock):
                    log_step(
                        f"⛔ القفل نشط (locked_by={locked_by}, "
                        f"locked_at={locked_at}, "
                        f"last_heartbeat={lock.get('last_heartbeat')}) — انتظار"
                    )
                    return False
                log_step(
                    f"⚠️ القفل قديم (heartbeat>{LOCK_HEARTBEAT_TIMEOUT_MIN}m "
                    f"AND locked_at>{LOCK_LOCKED_AT_TIMEOUT_HOUR}h) — نستولي عليه"
                )

        state['training_lock'] = {
            'is_locked': True,
            'locked_at': datetime.now(timezone.utc).isoformat(),
            'locked_by': WORKER_ID,
            'worker_id': WORKER_ID,
            'last_heartbeat': datetime.now(timezone.utc).isoformat(),
            'last_step': state.get('current_step', 0),
        }
        save_state(state)
        return True
    except Exception as e:
        log_step(f"⚠️ فشل طلب القفل (غير حرج، نتابع): {e}")
        return True


def release_lock(state_dict, reason="completed"):
    """
    تحرير القفل بعد انتهاء الجلسة. PRESERVE_FIELDS: الحفاظ على تعديلات اللوحة.
    """
    try:
        try:
            latest_path = hf_hub_download(
                repo_id=HF_REPO, filename="state.json",
                repo_type="model", token=HF_TOKEN
            )
            with open(latest_path) as f:
                latest_state = json.load(f)
            PRESERVE_FIELDS = [
                'account_usage', 'system_paused', 'usage_week_id',
                'disabled_accounts', 'all_accounts_exhausted_alerted'
            ]
            for field in PRESERVE_FIELDS:
                if field in latest_state:
                    state_dict[field] = latest_state[field]
            if 'account_usage' in latest_state:
                for uname, udata in latest_state['account_usage'].items():
                    if udata.get('manually_set'):
                        state_dict.setdefault('account_usage', {})[uname] = udata
        except Exception as merge_err:
            log_step(f"⚠️ release_lock merge warning (non-fatal): {merge_err}")

        state_dict['training_lock'] = {
            'is_locked': False,
            'locked_at': None,
            'worker_id': None,
            'last_heartbeat': datetime.now(timezone.utc).isoformat(),
            'last_step': state_dict.get('current_step', 0),
            'release_reason': reason,
        }
        save_state(state_dict)
    except Exception as e:
        log_step(f"⚠️ فشل تحرير القفل: {e}")


def heartbeat(state_dict, step):
    """
    نبضة قلب خفيفة — تحدّث state.json دون رفع checkpoint.
    """
    try:
        if 'training_lock' not in state_dict:
            state_dict['training_lock'] = {}
        state_dict['training_lock']['last_heartbeat'] = (
            datetime.now(timezone.utc).isoformat()
        )
        state_dict['training_lock']['last_step'] = step

        try:
            latest_path = hf_hub_download(
                repo_id=HF_REPO, filename="state.json",
                repo_type="model", token=HF_TOKEN
            )
            with open(latest_path) as f:
                latest_state = json.load(f)

            PRESERVE_FIELDS = [
                'account_usage', 'system_paused', 'usage_week_id',
                'disabled_accounts', 'all_accounts_exhausted_alerted'
            ]
            for field in PRESERVE_FIELDS:
                if field in latest_state:
                    state_dict[field] = latest_state[field]

            if 'account_usage' in latest_state:
                for uname, udata in latest_state['account_usage'].items():
                    if udata.get('manually_set'):
                        state_dict.setdefault('account_usage', {})[uname] = udata
        except Exception as merge_err:
            log_step(f"⚠️ heartbeat merge warning (non-fatal): {merge_err}")

        save_state(state_dict)
    except Exception as e:
        log_step(f"⚠️ heartbeat خطأ: {e}")


def load_state():
    try:
        path = hf_hub_download(
            repo_id=HF_REPO, filename="state.json",
            repo_type="model", token=HF_TOKEN
        )
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {
            "current_step": START_STEP,
            "target_steps": TARGET_STEP,
            "current_loss": None,
            "history": [],
            "best_loss": float('inf'),
            "updated_at": None,
            "gpu_hours_used": 0,
            "training_lock": {"is_locked": False},
        }


def save_state(state_dict, _retries=3):
    """
    v13.2: 3 محاولات رفع مع exponential backoff (1s, 2s).
    """
    last_exc = None
    for attempt in range(_retries):
        try:
            local = "state.json"
            with open(local, 'w') as f:
                json.dump(state_dict, f, ensure_ascii=False, indent=2, default=str)
            upload_file(
                path_or_fileobj=local,
                path_in_repo="state.json",
                repo_id=HF_REPO,
                repo_type="model",
                token=HF_TOKEN,
            )
            return True
        except Exception as e:
            last_exc = e
            if attempt < _retries - 1:
                time.sleep(2 ** attempt)
    log_step(f"⚠️ فشل رفع state.json بعد {_retries} محاولات: {last_exc}")
    return False


# ──────────────────────────────────────────────────────────────────────────────
# الجهاز
# ──────────────────────────────────────────────────────────────────────────────
def setup_device():
    if torch.cuda.is_available():
        n_gpus = torch.cuda.device_count()
        device = torch.device('cuda')
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        log_step(f"🎮 GPU: {gpu_name} ({vram_gb:.1f} GB) × {n_gpus}")
        return device, n_gpus
    log_step("⚠️ لا GPU متاح — سنتدرب على CPU (بطيء جداً)")
    return torch.device('cpu'), 0


device, N_GPUS = setup_device()


# ──────────────────────────────────────────────────────────────────────────────
# تحميل hepl_architecture.py
# ──────────────────────────────────────────────────────────────────────────────
def load_hepl_architecture():
    log_step("⬇️  تنزيل hepl_architecture.py من المستودع الخاص...")
    arch_path = hf_hub_download(
        repo_id=HEPL_REPO,
        filename="hepl_architecture.py",
        repo_type="model",
        token=HF_TOKEN,
    )
    shutil.copy(arch_path, "/tmp/hepl_architecture.py")
    if "/tmp" not in sys.path:
        sys.path.insert(0, "/tmp")
    log_step("✅ hepl_architecture.py جاهز")


def load_tokenizer():
    log_step("📖 تحميل Qwen2.5 tokenizer...")
    tok = AutoTokenizer.from_pretrained(
        "Qwen/Qwen2.5-0.5B",
        use_fast=True,
        trust_remote_code=True,
    )
    global IM_START_ID, IM_END_ID, PAD_ID
    IM_START_ID = tok.convert_tokens_to_ids("<|im_start|>")
    IM_END_ID = tok.convert_tokens_to_ids("<|im_end|>")
    PAD_ID = tok.pad_token_id if tok.pad_token_id is not None else 151643
    log_step(f"   IM_START={IM_START_ID}, IM_END={IM_END_ID}, PAD={PAD_ID}")
    return tok


# ──────────────────────────────────────────────────────────────────────────────
# Trilingual Mixture Loader — v14.0
# ──────────────────────────────────────────────────────────────────────────────
CLEAN_DATASET_REPO = "smart-force/xandra-sft-corpus"
CLEAN_MIXTURE_DIR  = "trilingual_sft_28k"        # v14.0: clean_mixture_v2_1 → trilingual_sft_28k
N_CLEAN_FILES      = 54                          # v14.0: 41 → 54 ملف parquet

# ثوابت Stratified Sampling المزدوج (لغوي × مجالي) — v14.0
LANGUAGES       = ("AR", "EN", "RU")
CATEGORIES      = ("knowledge", "dialogue", "translation")

# نسب لغوية مستهدفة في كل دفعة (مجموع = 1.0)
LANG_TARGET = {"AR": 0.40, "EN": 0.35, "RU": 0.25}
# نسب مجالية مستهدفة في كل دفعة (مجموع = 1.0)
CATEGORY_TARGET = {"knowledge": 0.50, "dialogue": 0.30, "translation": 0.20}

# توجيه الفضاءات المعرفية حسب (الفئة، الـ toggle):
#   knowledge    → 0 (موسوعي) / 3 (تطبيقي)   بالتبادل
#   dialogue     → 1 (حوار مفتوح) / 2 (موجّه) بالتبادل
#   translation  → 0 (ترجمة صرفة) / 1 (مع سياق) بالتبادل
# (v13.3 كان: translation→{0,3}, dialogue→{1,2}؛ أضفنا knowledge وأزلنا
#  تسرّب الترجمة للفضاء الموسوعي 3.)
MANIFOLD_ROUTING = {
    "knowledge":    (0, 3),
    "dialogue":     (1, 2),
    "translation":  (0, 1),
}

CLEAN_RECORDS = []
# v14.0: فهارس مزدوجة [language][category] = [idx, ...]
CLEAN_LANG_CATEGORY_INDEX = {
    "AR": {"knowledge": [], "dialogue": [], "translation": []},
    "EN": {"knowledge": [], "dialogue": [], "translation": []},
    "RU": {"knowledge": [], "dialogue": [], "translation": []},
}
_CLEAN_TOGGLE = {"knowledge": 0, "dialogue": 0, "translation": 0}
# v14.0: عجز تراكمي لكل خلية (lang, cat) عبر الدفعات الصغيرة — يحل مشكلة
# BATCH_SIZE صغير (4 على T4×2) حيث لا يمكن تمثيل 9 خلايا بدفعة واحدة.
# يُستهلك العجز تدريجيًا على مدى GRAD_ACCUM_STEPS دفعات (مجموع = 16).
_QUOTA_DEFICIT = {
    (lang, cat): 0.0
    for lang in ("AR", "EN", "RU")
    for cat in ("knowledge", "dialogue", "translation")
}
# EMA لمراقبة التوزيع الفعلي عبر آخر دفعات (v14.0)
_LANG_EMA = {"AR": 0.40, "EN": 0.35, "RU": 0.25}
_LANG_EMA_ALPHA = 0.3


def _safe_str(v):
    if v is None:
        return ""
    try:
        if isinstance(v, float) and math.isnan(v):
            return ""
    except TypeError:
        pass
    return str(v).strip()


def load_clean_mixture():
    """
    v14.0: تحميل جميع ملفات trilingual_sft_28k/part_*.parquet
    وبناء فهارس مزدوجة [language][category] = [idx, ...].
    """
    global CLEAN_RECORDS, CLEAN_LANG_CATEGORY_INDEX

    if CLEAN_RECORDS:
        return

    import pandas as pd

    log_step(
        f"📥 تحميل Trilingual Mixture v14.0 — {N_CLEAN_FILES} ملف parquet "
        f"من {CLEAN_DATASET_REPO}/{CLEAN_MIXTURE_DIR}/"
    )

    CLEAN_RECORDS = []
    # إعادة تهيئة الفهارس (مزدوجة: لغة × فئة)
    CLEAN_LANG_CATEGORY_INDEX = {
        lang: {cat: [] for cat in CATEGORIES} for lang in LANGUAGES
    }
    skipped = 0
    lang_raw_counter = {}     # للتشخيص إن جاء رمز لغة غير متوقع

    for part in range(1, N_CLEAN_FILES + 1):
        # v14.0: نمط اسم الملف الفعلي على HF هو trilingual_sft_28k_part_0001.parquet..0054.parquet
        # نضعه أولاً لتجنّب 54 طلب 404 عند الإقلاع (ملاحظة Gemini 2)
        candidates = [
            f"{CLEAN_MIXTURE_DIR}/trilingual_sft_28k_part_{part:04d}.parquet",  # النمط الفعلي على HF (أولاً)
            f"{CLEAN_MIXTURE_DIR}/part_{part:04d}.parquet",                      # احتياط (نمط قديم)
            f"{CLEAN_MIXTURE_DIR}/mixture_v2_1_part_{part:04d}.parquet",         # احتياط (نمط v1.1)
        ]
        local_pq = None
        last_err = None
        for filename in candidates:
            try:
                local_pq = hf_hub_download(
                    repo_id=CLEAN_DATASET_REPO,
                    filename=filename,
                    repo_type="dataset",
                    token=HF_TOKEN,
                )
                break
            except Exception as e:
                last_err = e
        if local_pq is None:
            log_step(f"   ⚠️ تخطّي part {part:04d}: {type(last_err).__name__}: {last_err}")
            skipped += 1
            continue
        try:
            df = pd.read_parquet(local_pq)
        except Exception as e:
            log_step(f"   ⚠️ فشل قراءة part {part:04d}: {type(e).__name__}: {e}")
            skipped += 1
            continue

        for _, row in df.iterrows():
            text = _safe_str(row.get("text", ""))
            if not text:
                prompt = _safe_str(row.get("prompt", ""))
                response = _safe_str(row.get("response", ""))
                if prompt or response:
                    text = (prompt + "\n" + response).strip()

            if len(text) < 20:
                skipped += 1
                continue

            category = _safe_str(row.get("category", "")).lower()
            if category not in CATEGORIES:
                # v13.3 كان يحوّل أي فئة أخرى إلى "dialogue".
                # v14.0: نحوّل إلى "knowledge" لأنه الفئة الأكبر (64.6%)
                # وأكثر أمانًا من تحويل كل شيء إلى dialogue.
                category = "knowledge"

            language = _safe_str(row.get("language", "")).upper()
            # تسوية رموز اللغة (e.g., "ar", "Ar", "ARABIC" → "AR")
            lang_norm = {
                "AR": "AR", "ARABIC": "AR",
                "EN": "EN", "ENGLISH": "EN",
                "RU": "RU", "RUSSIAN": "RU", "RUS": "RU",
            }.get(language, language)
            if lang_norm not in LANGUAGES:
                # سجل اللغات غير المتوقعة للتشخيص
                lang_raw_counter[language] = lang_raw_counter.get(language, 0) + 1
                # أسقط السجل بدل تحويله عشوائيًا — أفضل من تلويث توزيع لغة
                skipped += 1
                continue

            source = _safe_str(row.get("source", ""))

            idx = len(CLEAN_RECORDS)
            CLEAN_RECORDS.append({
                "text": text,
                "category": category,
                "language": lang_norm,
                "source": source,
            })
            CLEAN_LANG_CATEGORY_INDEX[lang_norm][category].append(idx)

        if part % 10 == 0 or part == N_CLEAN_FILES:
            log_step(
                f"   📦 part {part:02d}/{N_CLEAN_FILES} — "
                f"تراكمي {len(CLEAN_RECORDS):,} سجل"
            )

    total = len(CLEAN_RECORDS)
    # ملخص اللغة × الفئة
    lang_cat_summary = {
        lang: {cat: len(CLEAN_LANG_CATEGORY_INDEX[lang][cat]) for cat in CATEGORIES}
        for lang in LANGUAGES
    }
    log_step(
        f"✅ Trilingual Mixture جاهز: {total:,} سجل "
        f"(skipped={skipped:,})"
    )
    log_step(f"   📊 مصفوفة اللغة × الفئة:")
    for lang in LANGUAGES:
        parts = " | ".join(
            f"{cat}={lang_cat_summary[lang][cat]:,}" for cat in CATEGORIES
        )
        log_step(f"      {lang}: {parts}  (مجموع={sum(lang_cat_summary[lang].values()):,})")

    if total == 0:
        raise RuntimeError("❌ لم يتم تحميل أي سجل من trilingual_sft_28k!")

    # تحقق من توفر عينة كافية لكل خلية (language × category) لتغذية
    # Stratified Sampling دون استنزاف سريع.
    min_required_per_cell = 50
    empty_cells = []
    for lang in LANGUAGES:
        for cat in CATEGORIES:
            n = len(CLEAN_LANG_CATEGORY_INDEX[lang][cat])
            if n < min_required_per_cell:
                empty_cells.append(f"{lang}/{cat}={n}")
    if empty_cells:
        log_step(
            f"⚠️ تحذير: خلايا ناقصة (< {min_required_per_cell} سجل): "
            f"{', '.join(empty_cells)} — قد ينحرف Stratified Sampling"
        )

    # إنذار عن لغات غير متوقعة في البيانات
    if lang_raw_counter:
        log_step(
            f"⚠️ رموز لغة غير معترف بها (أُسقطت): {lang_raw_counter}"
        )


def get_batch(batch_size=None, max_len=MAX_LEN, tokenizer=None):
    """
    v14.0: Stratified Sampling مزدوج (لغوي × مجالي).
      • لغوي: AR 40% / EN 35% / RU 25%  (LANG_TARGET)
      • مجالي: knowledge 50% / dialogue 30% / translation 20%  (CATEGORY_TARGET)

    الاستراتيجية — Micro-batch Rollover:
      عند BATCH_SIZE صغير (e.g. 4 على T4×2) لا يمكن تمثيل 9 خلايا بمجموع 4.
      لذا نحتفظ بـ "عجز تراكمي" لكل خلية عبر الدفعات، ونُضيف إليه حصة الدفعة
      الحالية (batch_size * p_lang * p_cat) ثم نأخذ floor فقط. العجز ينتقل
      للدفعة التالية. بعد GRAD_ACCUM_STEPS دفعات (مجموع = Effective Batch
      = 16) يُستهلك العجز تمامًا → التوزيع النهائي على مستوى الخطوة مطابق
      للمستهدف (AR40/EN35/RU25 × K50/D30/T20).

    توجيه الفضاءات (MANIFOLD_ROUTING):
      knowledge → {0,3}  | dialogue → {1,2}  | translation → {0,1}
    """
    global _CLEAN_TOGGLE, _LANG_EMA

    if batch_size is None:
        batch_size = BATCH_SIZE
    if tokenizer is None:
        raise RuntimeError("get_batch يتطلب tokenizer.")
    if not CLEAN_RECORDS:
        raise RuntimeError("CLEAN_RECORDS فارغ — لم يتم تحميل Trilingual Mixture.")

    # ── حساب الحصص المثالية لكل خلية (lang, cat) ─────────────────────────
    # Micro-batch Rollover: نُضيف الحصة العائمة للدفعة الحالية إلى العجز
    # التراكمي المتبقي من الدفعات السابقة، ثم نأخذ floor فقط. العجز المتبقي
    # يُحفظ في _QUOTA_DEFICIT ويُستهلك في الدفعات اللاحقة.
    quotas = {}
    for lang in LANGUAGES:
        for cat in CATEGORIES:
            cell_quota = batch_size * LANG_TARGET[lang] * CATEGORY_TARGET[cat]
            # العجز التراكمي = ما تبقى من دفعات سابقة + حصة هذه الدفعة
            accumulated = _QUOTA_DEFICIT[(lang, cat)] + cell_quota
            take = int(accumulated)  # خذ الجزء الصحيح فقط
            quotas[(lang, cat)] = take
            _QUOTA_DEFICIT[(lang, cat)] = accumulated - take  # الباقي ينتقل

    # ── أخذ العينات لكل خلية ─────────────────────────────────────────────
    chosen_indices = []
    actual_lang_counts = {lang: 0 for lang in LANGUAGES}
    empty_cells_used = []
    for lang in LANGUAGES:
        for cat in CATEGORIES:
            n_cell = quotas[(lang, cat)]
            if n_cell <= 0:
                continue
            pool = CLEAN_LANG_CATEGORY_INDEX[lang][cat]
            if not pool:
                # الخلية فارغة في الكوربوس — سجّل وتخطّ
                empty_cells_used.append(f"{lang}/{cat}={n_cell}")
                continue
            picks = random.choices(pool, k=n_cell)
            chosen_indices.extend(picks)
            actual_lang_counts[lang] += n_cell

    if empty_cells_used:
        # مرّر تحذيرًا مرة كل 250 خطوة (نترك المراقبة للمتصل)
        pass

    if not chosen_indices:
        raise RuntimeError(
            "❌ لا توجد عينات صالحة لأي خلية — الكوربوس فارغ أو كل الفهارس فارغة."
        )

    random.shuffle(chosen_indices)
    samples = [CLEAN_RECORDS[i] for i in chosen_indices]

    # ── توجيه الفضاءات المعرفية ──────────────────────────────────────────
    input_list = []
    manifold_list = []
    for rec in samples:
        cat = rec["category"]
        pair = MANIFOLD_ROUTING[cat]
        toggle = _CLEAN_TOGGLE[cat]
        manifold = pair[toggle % 2]
        _CLEAN_TOGGLE[cat] = toggle + 1

        toks = tokenizer(
            rec["text"],
            return_tensors='pt',
            padding='max_length',
            truncation=True,
            max_length=max_len,
        )['input_ids'][0].clamp(0, VOCAB_SIZE - 1)

        input_list.append(toks)
        manifold_list.append(manifold)

    # ── تحديث EMA للتوزيع اللغوي (للمراقبة) ───────────────────────────────
    actual_total = max(sum(actual_lang_counts.values()), 1)
    for lang in LANGUAGES:
        observed = actual_lang_counts[lang] / actual_total
        _LANG_EMA[lang] = (EMA_ALPHA * observed
                          + (1 - EMA_ALPHA) * _LANG_EMA[lang])

    return {
        "input_ids": torch.stack(input_list),
        "target_manifold": torch.tensor(manifold_list, dtype=torch.long),
    }


def get_lang_distribution_ema():
    """v14.0: إرجاع EMA لنسبة كل لغة في آخر الدفعات (للمراقبة/التتبع)."""
    return dict(_LANG_EMA)


# ──────────────────────────────────────────────────────────────────────────────
# Response-Only Loss Masking
# ──────────────────────────────────────────────────────────────────────────────
_ASSISTANT_HEADER_IDS = None


def init_assistant_header_pattern(tokenizer):
    global _ASSISTANT_HEADER_IDS
    _ASSISTANT_HEADER_IDS = tokenizer.encode(
        "<|im_start|>assistant\n", add_special_tokens=False
    )
    log_step(f"   نمط assistant header = {_ASSISTANT_HEADER_IDS}")


def build_response_mask(input_ids, attention_mask=None):
    """
    قناع الإجابة: فقط محتوى الرد بعد <|im_start|>assistant\\n
    مع تضمين <|im_end|> واستبعاد PAD_ID.
    """
    B, T = input_ids.shape
    mask = torch.zeros_like(input_ids, dtype=torch.bool)
    header_ids = _ASSISTANT_HEADER_IDS

    if header_ids is None:
        if attention_mask is not None:
            return attention_mask.bool()
        return input_ids != PAD_ID

    header_len = len(header_ids)
    if attention_mask is None:
        attention_mask = (input_ids != PAD_ID)

    for b in range(B):
        ids = input_ids[b].tolist()
        in_response = False
        t = 0
        while t < T:
            if (not in_response) and ids[t] == IM_START_ID:
                window = ids[t:t + header_len]
                if window == header_ids:
                    in_response = True
                    t = t + header_len
                    continue
            if in_response:
                mask[b, t] = True
                if ids[t] == IM_END_ID:
                    in_response = False
            t += 1

    final_mask = mask & (input_ids != PAD_ID) & attention_mask.bool()
    return final_mask


def compute_response_only_loss(logits, labels, response_mask):
    """
    CE loss على توكنات رد المساعد فقط.
    v13.1: F.cross_entropy(reduction='none') بدل F.log_softmax + gather
    (ذاكرة أقل ~50%).
    """
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    shift_mask = response_mask[..., 1:].contiguous()

    vocab_size = shift_logits.size(-1)
    loss_per_token = F.cross_entropy(
        shift_logits.float().view(-1, vocab_size),
        shift_labels.view(-1),
        reduction='none',
    ).view(shift_labels.shape)

    masked = loss_per_token * shift_mask.float()
    n_tokens = shift_mask.float().sum().clamp(min=1.0)
    return masked.sum() / n_tokens


# ──────────────────────────────────────────────────────────────────────────────
# المراقبة الثلاثية
# ──────────────────────────────────────────────────────────────────────────────
def compute_gate_metrics(routing_shares):
    """
    routing_shares: tensor [4] — 0=M_real, 1=M_intu, 2=M_imag, 3=M_rat
    """
    s = routing_shares.detach().cpu().tolist()

    entropy = -sum(p * math.log(p + 1e-8) for p in s)

    sorted_s = sorted(s)
    n = len(sorted_s)
    total = sum(sorted_s)
    if total < 1e-8:
        gini = 0.0
    else:
        weighted_sum = sum((i + 1) * v for i, v in enumerate(sorted_s))
        gini = (2 * weighted_sum - (n + 1) * total) / (n * total)

    target = torch.tensor([0.25, 0.25, 0.25, 0.25])
    drift = float((routing_shares.detach().cpu() - target).abs().mean())

    return {
        "entropy": round(entropy, 4),
        "gini": round(gini, 4),
        "drift": round(drift, 4),
        "shares": {
            k: round(v, 4)
            for k, v in zip(["M_real", "M_intu", "M_imag", "M_rat"], s)
        },
    }


def check_safety_violation(metrics, step):
    violations = []
    if not (ENTROPY_MIN <= metrics["entropy"] <= ENTROPY_MAX):
        violations.append(
            f"entropy={metrics['entropy']:.4f} خارج [{ENTROPY_MIN}, {ENTROPY_MAX}]"
        )
    if metrics["gini"] >= GINI_MAX:
        violations.append(f"gini={metrics['gini']:.4f} ≥ {GINI_MAX} (تركّز خطير)")
    if metrics["drift"] >= DRIFT_MAX:
        violations.append(f"drift={metrics['drift']:.4f} ≥ {DRIFT_MAX} (انحراف خطير)")

    if violations:
        return True, f"step {step}: " + " | ".join(violations)
    return False, ""


# ──────────────────────────────────────────────────────────────────────────────
# النموذج — XandraHEPL وحدها
# ──────────────────────────────────────────────────────────────────────────────
def build_hepl_model():
    from hepl_architecture import XandraHEPL

    log_step(
        f"🏗️  بناء XandraHEPL وحدها (165.7M — 4 فضاءات معرفية، "
        f"GC={USE_GRADIENT_CHECKPOINTING})..."
    )
    model = XandraHEPL(
        vocab_size=VOCAB_SIZE,
        dim=MODEL_DIM,
        n_layers=N_LAYERS,
        n_heads=N_HEADS,
        n_kv_heads=N_KV_HEADS,
        max_seq_len=MAX_LEN,
        use_gradient_checkpointing=USE_GRADIENT_CHECKPOINTING,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    log_step(f"🧠 XandraHEPL: {n_params:,} معامل ({n_params / 1e6:.1f}M)")
    return model


def apply_surgical_grafting(model):
    """
    تحميل checkpoints/base_150k.pt وتطبيق graft_from_xandra_modern.
    (من smoke_test_graft.py: 148 tensor منقول، Missing=0, Unexpected=0)
    """
    log_step("🩺 تنزيل checkpoints/base_150k.pt...")
    base_path = hf_hub_download(
        repo_id=HF_REPO,
        filename="checkpoints/base_150k.pt",
        repo_type="model",
        token=HF_TOKEN,
    )
    log_step(f"   ✅ base_150k.pt نُزّل: {os.path.getsize(base_path) / 1e6:.0f} MB")

    from hepl_architecture import graft_from_xandra_modern

    log_step("🩺 تطبيق Surgical Grafting (sigma=0.001)...")
    model = graft_from_xandra_modern(
        model, base_path, sigma=0.001, device=str(device)
    )
    n_params = sum(p.numel() for p in model.parameters())
    log_step(
        f"✅ Surgical Grafting مكتمل — {n_params:,} معامل "
        f"({n_params / 1e6:.1f}M)"
    )
    return model


def verify_m_real_norm(model, tokenizer):
    log_step("🔎 التحقق من M_real_norm بعد التطعيم...")
    try:
        with torch.no_grad():
            raw = get_raw_model(model)
            batch = get_batch(batch_size=1, max_len=MAX_LEN, tokenizer=tokenizer)
            input_ids = batch["input_ids"].to(device)
            t_manifold = batch["target_manifold"].to(device)
            out = raw(
                input_ids,
                targets=input_ids,
                step=0,
                target_manifold=t_manifold,
            )
            m_real = out.get("m_real_norm", None)
            if m_real is not None:
                m_val = float(m_real.mean().item())
                log_step(f"   ✅ M_real_norm = {m_val:.6f}")
            else:
                log_step("   ⚠️ M_real_norm غير متاح في مخرجات forward — نتابع")
    except Exception as e:
        log_step(f"   ⚠️ تعذّر التحقق من M_real_norm: {type(e).__name__}: {e}")


# ════════════════════════════════════════════════════════════════════════════
# v13.3: دالة التحقق القبلي init_sanity_check — قبل DataParallel
# ════════════════════════════════════════════════════════════════════════════
def init_sanity_check(model, tokenizer, dev):
    """
    v13.3: Pre-flight forward pass على 3 نصوص AR/EN/RU قبل تشغيل التدريب.

    الفحوصات:
      • logits.std > 0.5 (النموذج لا يُخرج uniform logits)
      • unique argmax tokens > 1 (لا "AAAA" mode)
      • drift < 0.20 (توجيه متوازن في البداية — عتبة أوسع من DRIFT_MAX=0.15
        لأن drift بعد grafting قد يكون أعلى قليلاً قبل التدريب)

    يرفع RuntimeError عند أي فشل — يمنع استهلاك دقائق GPU على نموذج فاسد.
    """
    log_step("🔍 init_sanity_check — pre-flight forward pass (AR/EN/RU)...")

    test_prompts = [
        ("AR", "مرحبا كيف حالك؟"),
        ("EN", "hi how are you?"),
        ("RU", "Привет, как дела?"),
    ]

    raw_model = get_raw_model(model)
    raw_model.eval()

    all_ok = True
    failures = []

    with torch.no_grad():
        for lang, prompt in test_prompts:
            try:
                ids = tokenizer(prompt, return_tensors='pt')['input_ids'].to(dev)
                out = raw_model(ids, targets=ids, step=0)

                logits = out.get("logits")
                if logits is None:
                    failures.append(f"{lang}: logits=None في مخرجات forward")
                    all_ok = False
                    continue

                logit_std = float(logits.std().item())
                preds = logits.argmax(dim=-1)[0].tolist()
                unique_count = len(set(preds))
                argmax_text = tokenizer.decode(preds, skip_special_tokens=True)[:60]

                # routing_shares (إن وُجدت)
                rs_str = "n/a"
                drift_val = None
                if out.get("routing_shares") is not None:
                    rs = out["routing_shares"]
                    if isinstance(rs, torch.Tensor):
                        if rs.ndim > 1:
                            rs = rs.mean(dim=0)
                        rs_list = rs.detach().cpu().tolist()
                        rs_str = str([f"{x:.4f}" for x in rs_list])
                        # drift عن التوزيع المثالي [0.25 × 4]
                        target_vals = [0.25, 0.25, 0.25, 0.25]
                        drift_val = sum(
                            abs(a - b) for a, b in zip(rs_list, target_vals)
                        ) / 4.0

                log_step(
                    f"   [{lang}] logits.std={logit_std:.4f} | "
                    f"unique_tokens={unique_count}/{len(preds)} | "
                    f"argmax={argmax_text!r}"
                )
                log_step(f"        routing_shares={rs_str}")
                if drift_val is not None:
                    log_step(f"        drift={drift_val:.4f}")

                # ─── الفحوصات ───────────────────────────────────────────
                if logit_std <= 0.5:
                    failures.append(
                        f"{lang}: logits.std={logit_std:.4f} ≤ 0.5 (شبه uniform)"
                    )
                    all_ok = False
                if unique_count <= 1:
                    failures.append(
                        f"{lang}: unique argmax tokens={unique_count} "
                        f"(احتمال AAAA mode)"
                    )
                    all_ok = False
                if drift_val is not None and drift_val > 0.20:
                    failures.append(
                        f"{lang}: drift={drift_val:.4f} > 0.20 (توجيه غير متوازن)"
                    )
                    all_ok = False

            except Exception as e:
                failures.append(f"{lang}: {type(e).__name__}: {e}")
                all_ok = False

    # إعادة النموذج إلى وضع التدريب
    raw_model.train()

    if not all_ok:
        err_msg = "init_sanity_check failed:\n  - " + "\n  - ".join(failures)
        log_step(f"❌ {err_msg}")
        raise RuntimeError(err_msg)

    log_step("✅ init_sanity_check PASSED — النموذج يُنتج توكنات متنوعة على AR/EN/RU")


def build_optimizer(model):
    log_step("🧹 تهيئة AdamW (XandraHEPL فقط — LR peak=3.0e-5)...")
    return torch.optim.AdamW(
        model.parameters(),
        lr=LR_WARMUP_START,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.01,
    )


def warmup_lr_schedule(step):
    """
    Warmup 150 خطوة ثم Cosine Decay إلى 3.0e-6.
    """
    relative = step - START_STEP
    if relative < 0:
        return LR_WARMUP_START
    if relative < WARMUP_STEPS:
        prog = relative / max(WARMUP_STEPS, 1)
        return LR_WARMUP_START + (LR_PEAK - LR_WARMUP_START) * prog

    total_steps = max(TARGET_STEP - START_STEP, 1)
    cos_p = (relative - WARMUP_STEPS) / max(total_steps - WARMUP_STEPS, 1)
    cos_f = 0.5 * (1.0 + math.cos(math.pi * cos_p))
    return LR_FLOOR + (LR_PEAK - LR_FLOOR) * cos_f


def initialize_model_and_optimizer(tokenizer, state):
    """
    v13.2: torch.load مرة واحدة فقط.
    v13.3: يضبط state["graft_applied"] للمسار المُختار.

    - latest_step ≥ TARGET_STEP → خروج مبكر.
    - START_STEP < latest_step < TARGET_STEP → استئناف (بدون grafting).
    - وإلا → grafting من base_150k.pt.
    """
    model = build_hepl_model()

    latest_step = 0
    latest_path = None
    ckpt = None
    try:
        latest_path = hf_hub_download(
            repo_id=HF_REPO,
            filename="checkpoints/latest.pt",
            repo_type="model",
            token=HF_TOKEN,
        )
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        latest_step = int(ckpt.get("step", 0))
    except Exception as e:
        log_step(
            f"   ℹ️ لا يوجد checkpoints/latest.pt أو تعذّر تحميله: {type(e).__name__}"
        )
        ckpt = None

    if latest_step >= TARGET_STEP:
        log_step(
            f"✅ التدريب مكتمل بالفعل عند {latest_step:,} — "
            f"(TARGET_STEP={TARGET_STEP:,}) — لا شيء لفعله"
        )
        os._exit(0)

    if START_STEP < latest_step < TARGET_STEP and ckpt is not None:
        log_step(
            f"🔄 استئناف من checkpoints/latest.pt @ step {latest_step:,} "
            f"(> {START_STEP:,} و < {TARGET_STEP:,}) — دون إعادة تطعيم"
        )
        state_dict = ckpt.get("model_state", {})
        clean_sd = {
            k.replace("module.", "").replace("_orig_mod.", ""): v
            for k, v in state_dict.items()
        }
        missing, unexpected = model.load_state_dict(clean_sd, strict=False)
        log_step(
            f"   ✅ model_state مُحمّل (missing={len(missing)}, "
            f"unexpected={len(unexpected)})"
        )

        optimizer = build_optimizer(model)
        if "optimizer_state" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state"])
                log_step("   ✅ optimizer_state مُحمّل (الزخوم m/v مُستعادة)")
            except Exception as e:
                log_step(f"   ⚠️ فشل تحميل optimizer_state: {e}")
        state["graft_applied"] = False
        return model, optimizer, latest_step

    log_step("🩺 لا استئناف بعد 150,000 — البدء من base_150k.pt مع Surgical Grafting")
    model = apply_surgical_grafting(model)
    verify_m_real_norm(model, tokenizer)
    optimizer = build_optimizer(model)
    # v13.3: توثيق التطعيم في state.json
    state["graft_applied"] = True
    state["graft_at"] = datetime.now(timezone.utc).isoformat()
    state["graft_source"] = "checkpoints/base_150k.pt"
    return model, optimizer, START_STEP


# ──────────────────────────────────────────────────────────────────────────────
# DataParallel
# ──────────────────────────────────────────────────────────────────────────────
def wrap_data_parallel(model):
    global BATCH_SIZE
    if N_GPUS > 1:
        log_step(f"🚀 تفعيل DataParallel على {N_GPUS} GPUs")
        model = nn.DataParallel(model)
        BATCH_SIZE = BATCH_SIZE * N_GPUS
        log_step(f"   ✅ DataParallel مُفعّل — BATCH_SIZE → {BATCH_SIZE}")
    else:
        log_step("   بطاقة GPU واحدة — لا حاجة لـ DataParallel")
    return model


def get_raw_model(model):
    raw = model.module if hasattr(model, 'module') else model
    raw = raw._orig_mod if hasattr(raw, '_orig_mod') else raw
    return raw


def _tensor_mean(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.ndim > 0:
            return float(value.mean().item())
        return float(value.item())
    try:
        return float(value)
    except Exception:
        return None


# ──────────────────────────────────────────────────────────────────────────────
# Checkpoints
# ──────────────────────────────────────────────────────────────────────────────
def save_checkpoint(model, optimizer, step, loss, state, tag="latest"):
    """
    v13.2: latest.pt يُحدَّث كل LATEST_UPDATE_EVERY (2*SAVE_EVERY)
    أو عند TARGET_STEP.
    """
    try:
        raw_model = get_raw_model(model)
        checkpoint = {
            'model_state': raw_model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'step': step,
            'loss': float(loss),
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'config': {
                'batch_size': BATCH_SIZE,
                'grad_accum_steps': GRAD_ACCUM_STEPS,
                'max_len': MAX_LEN,
                'mixed_precision': USE_MIXED_PRECISION,
                'gradient_checkpointing': USE_GRADIENT_CHECKPOINTING,
                'model': 'XandraHEPL_v14_0',
                'params': sum(p.numel() for p in raw_model.parameters()),
                'dim': MODEL_DIM,
                'n_layers': N_LAYERS,
                'n_heads': N_HEADS,
                'n_kv_heads': N_KV_HEADS,
                'training_stage': TRAINING_STAGE,
                'lr_peak': LR_PEAK,
                'lr_floor': LR_FLOOR,
                'loss_equation': '(l_sft_resp + 0.01*l_bal + 0.05*l_gate) / GRAD_ACCUM_STEPS',
            },
        }

        local = f"{tag}.pt"
        torch.save(checkpoint, local)
        upload_file(
            path_or_fileobj=local,
            path_in_repo=f"checkpoints/{tag}.pt",
            repo_id=HF_REPO,
            repo_type="model",
            token=HF_TOKEN,
        )
        log_step(f"💾 تم رفع checkpoints/{tag}.pt @ step {step} (loss={loss:.4f})")

        if tag != "latest" and os.path.exists(local):
            try:
                os.remove(local)
                log_step(f"🗑️ تم حذف {local} المحلي بعد الرفع")
            except OSError:
                pass

        # v13.2: latest.pt كل LATEST_UPDATE_EVERY أو عند TARGET_STEP
        if tag != "latest":
            rel_step = step - START_STEP
            should_update_latest = (
                (rel_step % LATEST_UPDATE_EVERY == 0) or (step >= TARGET_STEP)
            )
            if should_update_latest:
                torch.save(checkpoint, "latest.pt")
                upload_file(
                    path_or_fileobj="latest.pt",
                    path_in_repo="checkpoints/latest.pt",
                    repo_id=HF_REPO,
                    repo_type="model",
                    token=HF_TOKEN,
                )
                log_step(f"💾 latest.pt محدَّث @ step {step}")

        state["current_step"] = step
        state["current_loss"] = float(loss)
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        save_state(state)

    except Exception as e:
        log_step(f"⚠️ فشل حفظ checkpoint ({tag}): {e}")


def emergency_checkpoint(model, optimizer, step, reason, state=None):
    """
    v13.2: يحدّث latest.pt + state.json (last_crash_reason).
    """
    try:
        raw_model = get_raw_model(model)
        checkpoint = {
            "model_state": raw_model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "step": step,
            "reason": reason,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        local = f"emergency_step_{step}.pt"
        torch.save(checkpoint, local)
        upload_file(
            path_or_fileobj=local,
            path_in_repo=f"checkpoints/emergency_step_{step}.pt",
            repo_id=HF_REPO,
            repo_type="model",
            token=HF_TOKEN,
        )
        log_step(f"🆘 تم رفع checkpoints/emergency_step_{step}.pt — السبب: {reason}")

        torch.save(checkpoint, "latest.pt")
        upload_file(
            path_or_fileobj="latest.pt",
            path_in_repo="checkpoints/latest.pt",
            repo_id=HF_REPO,
            repo_type="model",
            token=HF_TOKEN,
        )
        log_step(f"💾 latest.pt محدَّث من emergency @ step {step}")

        if state is not None:
            state["current_step"] = step
            state["last_crash_reason"] = reason
            state["last_crash_at"] = datetime.now(timezone.utc).isoformat()
            state["updated_at"] = datetime.now(timezone.utc).isoformat()
            save_state(state)

        if os.path.exists(local):
            try:
                os.remove(local)
            except OSError:
                pass
    except Exception as e:
        log_step(f"🆘 فشل emergency checkpoint: {e}")


# ──────────────────────────────────────────────────────────────────────────────
# حلقة التدريب الرئيسية
# ──────────────────────────────────────────────────────────────────────────────
def training_loop(model, optimizer, tokenizer, state):
    log_step("\n" + "═" * 70)
    log_step("🚀 بدء حلقة التدريب v14.0 — Clean Trilingual Stage 2 (Pre-flight Verified)")
    log_step(
        f"   من step {START_STEP:,} → {TARGET_STEP:,} "
        f"({TARGET_STEP - START_STEP:,} خطوة / تحديث AdamW فعلي)"
    )
    log_step(
        f"   BATCH={BATCH_SIZE} × GRAD_ACCUM={GRAD_ACCUM_STEPS} = "
        f"eff.batch {BATCH_SIZE * GRAD_ACCUM_STEPS}"
    )
    log_step(
        f"   LR: {LR_WARMUP_START} → {LR_PEAK} خلال {WARMUP_STEPS} خطوة، "
        f"ثم Cosine إلى {LR_FLOOR}"
    )
    log_step("   Loss = (L_sft_resp + 0.01·L_bal + 0.05·L_gate) / GRAD_ACCUM_STEPS")
    log_step(
        "   البيانات: trilingual_sft_28k — stratified "
        "AR40/EN35/RU25 × knowledge50/dialogue30/translation20"
    )
    log_step(
        f"   latest.pt يُحدَّث كل {LATEST_UPDATE_EVERY:,} خطوة "
        f"(توفير شبكة ~25%)"
    )
    log_step("═" * 70 + "\n")

    step = max(START_STEP, int(state.get("current_step", START_STEP)))
    log_step(f"📍 training_loop تبدأ من step={step:,}")
    start_time = time.time()

    import threading
    import queue as queue_mod

    class BatchPrefetcher:
        def __init__(self, batch_size, max_len, prefetch_count=2):
            self.batch_size = batch_size
            self.max_len = max_len
            self.prefetch_count = prefetch_count
            self.queue = queue_mod.Queue(maxsize=prefetch_count)
            self.stop_flag = False
            self.worker_thread = None

        def _background_loader(self):
            while not self.stop_flag:
                try:
                    batch = get_batch(
                        self.batch_size,
                        self.max_len,
                        tokenizer,
                    )
                    self.queue.put(batch, timeout=30)
                except Exception as e:
                    # v13.3: رسالة خطأ مع نوع الاستثناء و repr
                    log_step(
                        f"⚠️ خطأ في الـ prefetcher: "
                        f"{type(e).__name__}: {repr(e)}"
                    )
                    time.sleep(1)

        def start(self):
            self.worker_thread = threading.Thread(
                target=self._background_loader,
                daemon=True,
            )
            self.worker_thread.start()
            log_step(f"🚀 Prefetcher started (prefetch_count={self.prefetch_count})")

        def get(self):
            return self.queue.get(timeout=60)

        def stop(self):
            self.stop_flag = True

    prefetcher = BatchPrefetcher(BATCH_SIZE, MAX_LEN, PREFETCH_BATCHES)
    prefetcher.start()
    time.sleep(2)

    scaler = torch.amp.GradScaler('cuda', enabled=USE_MIXED_PRECISION)
    optimizer.zero_grad()

    m_real_norm_baseline = None
    last_telemetry_step = step
    last_out = None
    running_loss = 0.0
    crash_reason = None
    final_saved = False

    # v13.2: EMA للمراقبة عبر micro-batches
    ema_routing_shares = None
    ema_m_real = None

    try:
        while step < TARGET_STEP:
            elapsed_min = (time.time() - start_time) / 60
            if elapsed_min >= MAX_TIME_MINUTES:
                log_step(
                    f"⏰ بلغنا الحد الزمني ({MAX_TIME_MINUTES} دقيقة) — إنهاء نظيف"
                )
                crash_reason = "time_limit"
                break

            accum_loss = 0.0
            last_out = None
            current_lr = warmup_lr_schedule(step)

            for _micro in range(GRAD_ACCUM_STEPS):
                raw_batch = prefetcher.get()
                batch = raw_batch["input_ids"].to(device, non_blocking=True)
                t_manifold = raw_batch.get("target_manifold")
                if t_manifold is not None:
                    t_manifold = t_manifold.to(device, non_blocking=True)

                resp_mask = build_response_mask(batch)

                for pg in optimizer.param_groups:
                    pg['lr'] = current_lr

                stage2_step = max(0, step - START_STEP)

                with torch.amp.autocast(
                    'cuda',
                    enabled=USE_MIXED_PRECISION,
                    dtype=torch.float16,
                ):
                    out_dict = model(
                        batch,
                        targets=batch,
                        step=stage2_step,
                        target_manifold=t_manifold,
                    )
                    last_out = out_dict

                    # v13.2: EMA لـ routing_shares و m_real_norm
                    if out_dict.get("routing_shares") is not None:
                        _rs = out_dict["routing_shares"].detach()
                        if _rs.ndim > 1:
                            _rs = _rs.mean(dim=0)
                        if ema_routing_shares is None:
                            ema_routing_shares = _rs.clone()
                        else:
                            ema_routing_shares = (
                                EMA_ALPHA * _rs
                                + (1 - EMA_ALPHA) * ema_routing_shares
                            )

                    if out_dict.get("m_real_norm") is not None:
                        _mr = out_dict["m_real_norm"].detach().mean()
                        if ema_m_real is None:
                            ema_m_real = _mr.item()
                        else:
                            ema_m_real = (
                                EMA_ALPHA * _mr.item()
                                + (1 - EMA_ALPHA) * ema_m_real
                            )

                    logits = out_dict.get("logits", None)
                    l_sft_fwd = out_dict.get("l_sft", None)
                    if l_sft_fwd is None:
                        l_sft_fwd = torch.tensor(0.0, device=device)
                    elif l_sft_fwd.ndim > 0:
                        l_sft_fwd = l_sft_fwd.mean()

                    l_bal = out_dict.get("l_bal", None)
                    if l_bal is None:
                        l_bal = torch.tensor(0.0, device=device)
                    elif l_bal.ndim > 0:
                        l_bal = l_bal.mean()

                    l_gate = out_dict.get("l_gate", None)
                    if l_gate is None:
                        l_gate = torch.tensor(0.0, device=device)
                    elif l_gate.ndim > 0:
                        l_gate = l_gate.mean()

                    if logits is not None:
                        l_sft_resp = compute_response_only_loss(
                            logits, batch, resp_mask
                        )
                    else:
                        l_sft_resp = l_sft_fwd

                    loss = (
                        l_sft_resp
                        + (ALPHA_L_BAL * l_bal)
                        + (BETA_L_GATE * l_gate)
                    ) / GRAD_ACCUM_STEPS

                scaler.scale(loss).backward()
                accum_loss += loss.item()

                if not torch.isfinite(loss):
                    log_step(
                        f"[FATAL] non-finite loss at step {step}: {loss.item()}"
                    )
                    emergency_checkpoint(
                        model, optimizer, step, "non_finite_loss", state=state
                    )
                    raise RuntimeError("non_finite_loss")

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

            step += 1
            running_loss = accum_loss

            # ─── KillSwitch: M_real_norm (EMA) ─────────────────────────────
            if ema_m_real is not None:
                if m_real_norm_baseline is None:
                    m_real_norm_baseline = ema_m_real
                    log_step(
                        f"[KillSwitch] baseline M_real_norm = "
                        f"{m_real_norm_baseline:.6f}"
                    )
                else:
                    ratio = ema_m_real / max(m_real_norm_baseline, 1e-8)
                    if ratio < M_REAL_NORM_MIN_RATIO:
                        msg = (
                            f"step {step}: M_real_norm(EMA) ratio={ratio:.4f} "
                            f"< {M_REAL_NORM_MIN_RATIO} "
                            f"(ema={ema_m_real:.6f}, "
                            f"baseline={m_real_norm_baseline:.6f})"
                        )
                        log_step(f"🛑 [KillSwitch] {msg}")
                        emergency_checkpoint(
                            model, optimizer, step, "m_real_kill_switch", state=state
                        )
                        crash_reason = "m_real_kill_switch"
                        break

            # ─── المراقبة الثلاثية (EMA، بعد 100 خطوة إحماء) ──────────────
            if ema_routing_shares is not None and step >= START_STEP + 100:
                metrics = compute_gate_metrics(ema_routing_shares)
                violated, vmsg = check_safety_violation(metrics, step)
                if violated:
                    log_step(f"🛑 [SAFETY] {vmsg}")
                    emergency_checkpoint(
                        model, optimizer, step, "safety_monitor", state=state
                    )
                    crash_reason = "safety_monitor"
                    break

            # ─── Telemetry (EMA) ──────────────────────────────────────────
            if step - last_telemetry_step >= TELEMETRY_EVERY:
                metrics = None
                if ema_routing_shares is not None:
                    metrics = compute_gate_metrics(ema_routing_shares)

                l_bal_val = _tensor_mean(last_out.get("l_bal", None)) if last_out else None
                l_gate_val = _tensor_mean(last_out.get("l_gate", None)) if last_out else None

                log_step(
                    f"[TELEMETRY] step {step:,} | "
                    f"loss={running_loss:.4f} | "
                    f"lr={current_lr:.8f} | "
                    f"L_bal={l_bal_val if l_bal_val is not None else 'n/a'} | "
                    f"L_gate={l_gate_val if l_gate_val is not None else 'n/a'} | "
                    f"M_real(EMA)={ema_m_real if ema_m_real is not None else 'n/a'}"
                )
                if metrics is not None:
                    log_step(
                        f"   entropy={metrics['entropy']:.4f} | "
                        f"gini={metrics['gini']:.4f} | "
                        f"drift={metrics['drift']:.4f} | "
                        f"shares={metrics['shares']}"
                    )
                # v14.0: مراقبة توزيع اللغات الفعلي (EMA) مقابل المستهدف
                lang_ema = get_lang_distribution_ema()
                target_str = "AR40/EN35/RU25"
                actual_str = (
                    f"AR={lang_ema['AR']*100:.1f}%/"
                    f"EN={lang_ema['EN']*100:.1f}%/"
                    f"RU={lang_ema['RU']*100:.1f}%"
                )
                log_step(f"   [LANG EMA] {actual_str}  (target {target_str})")
                # إنذار عند انحراف ≥ 5% عن المستهدف لأي لغة
                for _lang in LANGUAGES:
                    dev = abs(lang_ema[_lang] - LANG_TARGET[_lang])
                    if dev >= 0.05:
                        log_step(
                            f"   ⚠️ انحراف {_lang} = {dev*100:.1f}% عن المستهدف — "
                            f"راجع توفّر الخلايا في load_clean_mixture"
                        )

                state["current_step"] = step
                heartbeat(state, step)
                last_telemetry_step = step

            # ─── حفظ دوري ─────────────────────────────────────────────────
            if step % SAVE_EVERY == 0 and step > START_STEP:
                save_checkpoint(
                    model, optimizer, step, running_loss, state,
                    tag=f"step_{step}"
                )
                if step >= TARGET_STEP:
                    final_saved = True
                    log_step(f"✅ اكتمل التدريب حتى step {step:,}")
                    break

        # نهاية while
        if step >= TARGET_STEP:
            if not final_saved:
                save_checkpoint(
                    model, optimizer, step, running_loss, state,
                    tag=f"step_{step}"
                )
                log_step(f"✅ اكتمل التدريب حتى step {step:,}")
            else:
                log_step(
                    f"🏁 التحقق النهائي: step={step:,} ≥ TARGET_STEP="
                    f"{TARGET_STEP:,} — الحفظ تم مسبقاً (لا ازدواج)"
                )
        else:
            if crash_reason:
                state["last_crash_reason"] = crash_reason
                state["last_crash_at"] = datetime.now(timezone.utc).isoformat()
            save_checkpoint(
                model, optimizer, step, running_loss, state,
                tag="latest"
            )
            log_step(f"⏹️ توقف التدريب عند step {step:,} — السبب: {crash_reason}")

    finally:
        prefetcher.stop()
        log_step("🛑 Prefetcher stopped")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main():
    log_step("=" * 70)
    log_step("Xandra Hope — xandra_worker.py v14.0 (Pre-flight Verified)")
    log_step("Clean Trilingual Stage 2: 150,000 → 166,000")
    log_step(f"Worker: {WORKER_ID}")
    log_step(f"Session started: {SESSION_STARTED_AT}")
    log_step("=" * 70)

    # v13.2: بذور إعادة الإنتاجية
    random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    state = load_state()
    if not acquire_lock():
        log_step("⛔ لم يتم الحصول على القفل — إنهاء العامل.")
        os._exit(0)

    try:
        load_hepl_architecture()
        tokenizer = load_tokenizer()
        init_assistant_header_pattern(tokenizer)
        load_clean_mixture()

        # v13.3: نُمرّر state إلى initialize_model_and_optimizer لتسجيل graft_applied
        model, optimizer, resume_step = initialize_model_and_optimizer(tokenizer, state)

        # v13.3: init_sanity_check قبل DataParallel (النموذج لا يزال raw)
        init_sanity_check(model, tokenizer, device)

        model = wrap_data_parallel(model)

        state["current_step"] = resume_step
        state["target_steps"] = TARGET_STEP
        save_state(state)

        training_loop(model, optimizer, tokenizer, state)

    except Exception as e:
        log_step(f"❌ خطأ فادح: {type(e).__name__}: {e}")
        log_step(traceback.format_exc())
        try:
            state["last_crash_reason"] = f"crash:{type(e).__name__}"
            state["last_crash_at"] = datetime.now(timezone.utc).isoformat()
            release_lock(state, reason=f"crash:{type(e).__name__}")
        except Exception:
            pass
        os._exit(0)

    try:
        release_lock(state, reason="completed")
    except Exception:
        pass

    log_step("🏁 انتهى العامل — os._exit(0)")
    os._exit(0)


if __name__ == "__main__":
    main()