"""config.py - the fixed settings of the study: classes, training recipe and certificate levels."""

CLASSES = ("Meningioma", "Glioma", "Pituitary")     # label 0, 1, 2
FOLDS = (1, 2, 3, 4, 5)
SEEDS = (0, 1, 2, 3, 4)                             # the five ensemble members
IMAGE_SIZE = 256

# Training recipe of every model (src/training/trainer.py)
RECIPE = {
    "epochs": 30,               # full schedule, no early stopping; the final weights are kept
    "warmup_epochs": 3,         # linear warm-up, then cosine decay
    "lr": 1e-4,
    "weight_decay": 1e-4,       # not applied to biases and normalization parameters
    "batch_size": 32,
    "label_smoothing": 0.05,
    "dropout": 0.2,
    "ema_decay": 0.998,         # the exponential moving average of the weights is evaluated and kept
}

# Certificate levels
DELTA = 0.10                    # allowed failure probability of the whole guarantee
DELTA_RISK = 0.05               # share of DELTA spent on the risk test
DELTA_PRED = 0.025              # ... on the predicted-class shares of the batch
DELTA_CONFUSION = 0.025         # ... on the confusion matrix of the calibration patients
ALPHAS = (0.02, 0.05)           # targets for the joint risk P(accepted and wrong)
FLAG_QUANTILE = 0.05            # a patient below this calibration quantile of the density is flagged
GATE_LEVEL = 0.05               # error level of the batch gate

# Evaluation design
CAL_FRACTION = 0.8              # share of the patient groups used for calibration
BATCH = 100                     # patients in a simulated target batch
N_RESAMPLES = 100               # random calibration / held-out divisions
