// OTOMATİK ÜRETİLDİ: ml/modeli_oyuna_aktar.py. Elle değiştirme; script'i yeniden çalıştır.
window.CHURN_MODEL = {
  "threshold": 0.5984962152163036,
  "intercept": -3.0813267757116,
  "numeric": [
    {
      "name": "level",
      "median": 5.0,
      "mean": 4.462962962962963,
      "scale": 1.945678620668006
    },
    {
      "name": "attempt_no",
      "median": 11.0,
      "mean": 13.24074074074074,
      "scale": 9.905451520333312
    },
    {
      "name": "attempt_in_level",
      "median": 2.0,
      "mean": 3.675925925925926,
      "scale": 3.3934269352504707
    },
    {
      "name": "duration_s",
      "median": 12.4595,
      "mean": 16.084467592592592,
      "scale": 12.587760054648095
    },
    {
      "name": "died",
      "median": 1.0,
      "mean": 0.6851851851851852,
      "scale": 0.4644420816290538
    },
    {
      "name": "jumps",
      "median": 5.0,
      "mean": 5.208333333333333,
      "scale": 3.45983902965313
    },
    {
      "name": "jumps_per_s",
      "median": 0.3661662394727206,
      "mean": 0.34657298600457015,
      "scale": 0.1321573247596175
    },
    {
      "name": "powerups",
      "median": 0.0,
      "mean": 0.17592592592592593,
      "scale": 0.3807571332398535
    },
    {
      "name": "mean_reaction_ms",
      "median": 969.0,
      "mean": 1134.8680906285072,
      "scale": 612.8719241619292
    },
    {
      "name": "consecutive_deaths",
      "median": 1.0,
      "mean": 2.5231481481481484,
      "scale": 3.3415760996727246
    },
    {
      "name": "deaths_in_level_so_far",
      "median": 2.0,
      "mean": 3.2916666666666665,
      "scale": 3.451130383791074
    },
    {
      "name": "deaths_so_far",
      "median": 7.0,
      "mean": 9.125,
      "scale": 8.067316606048273
    },
    {
      "name": "levels_completed_so_far",
      "median": 4.0,
      "mean": 4.1157407407407405,
      "scale": 2.7217458325914787
    },
    {
      "name": "play_time_so_far_s",
      "median": 156.321,
      "mean": 213.12628703703706,
      "scale": 177.70538576643955
    }
  ],
  "ordinal": [
    {
      "name": "experience",
      "categories": [
        "hic",
        "biraz",
        "cok"
      ],
      "fill": "hic",
      "mean": 0.5092592592592593,
      "scale": 0.5181049938347327
    }
  ],
  "nominal": [
    {
      "name": "device",
      "categories": [
        "dokunmatik",
        "klavye"
      ],
      "fill": "dokunmatik"
    },
    {
      "name": "prev_outcome",
      "categories": [
        "complete",
        "death",
        "yok"
      ],
      "fill": "death"
    }
  ],
  "coef": [
    1.0658138670684068,
    -0.18203929717086637,
    -0.7362603251347092,
    1.2044908428710261,
    0.6741521314538024,
    0.5375066548520974,
    -0.020434091829126335,
    -1.036650402265736,
    -2.6498681311778696,
    0.7811568518028226,
    -0.6287276999988508,
    -0.12122107125806822,
    -0.3032071040125928,
    0.09368815167017161,
    2.3297166793438207,
    -0.6069501079563343,
    0.6028626986073529,
    0.6581795273239314,
    0.28796651382608973,
    -0.9502334504990022
  ],
  "feature_names": [
    "sayisal__level",
    "sayisal__attempt_no",
    "sayisal__attempt_in_level",
    "sayisal__duration_s",
    "sayisal__died",
    "sayisal__jumps",
    "sayisal__jumps_per_s",
    "sayisal__powerups",
    "sayisal__mean_reaction_ms",
    "sayisal__consecutive_deaths",
    "sayisal__deaths_in_level_so_far",
    "sayisal__deaths_so_far",
    "sayisal__levels_completed_so_far",
    "sayisal__play_time_so_far_s",
    "ordinal__experience",
    "nominal__device_dokunmatik",
    "nominal__device_klavye",
    "nominal__prev_outcome_complete",
    "nominal__prev_outcome_death",
    "nominal__prev_outcome_yok"
  ],
  "trained": {
    "date": "2026-12-26",
    "rows": 216,
    "players": 13,
    "quits": 10,
    "C": 1.0,
    "cv_roc_auc": 0.863,
    "threshold_rule": "duyarlılığı en az 80% olan en yüksek eşik",
    "recall_at_threshold": 0.8
  }
};
