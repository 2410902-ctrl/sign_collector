import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical


FRAME_COUNT = 60
FEATURE_COUNT = 258


def feature_columns() -> list[str]:
    """데이터 수집기와 같은 순서의 258개 피처 이름을 만든다."""
    columns: list[str] = []
    for i in range(33):
        columns.extend([f"pose_{i}_x", f"pose_{i}_y", f"pose_{i}_z", f"pose_{i}_v"])
    for side in ["left_hand", "right_hand"]:
        for i in range(21):
            columns.extend([f"{side}_{i}_x", f"{side}_{i}_y", f"{side}_{i}_z"])
    return columns


def load_dataset(csv_dir: Path) -> tuple[np.ndarray, np.ndarray, list[Path]]:
    """폴더 안의 CSV 파일을 읽어 (샘플 수, 60, 258) 형태로 변환한다."""
    columns = feature_columns()
    sequences = []
    labels = []
    used_files = []

    for csv_path in sorted(csv_dir.glob("*.csv")):
        df = pd.read_csv(csv_path)

        missing = [col for col in ["frame_idx", "label", *columns] if col not in df.columns]
        if missing:
            print(f"[건너뜀] {csv_path.name}: 누락 컬럼 {missing[:5]}")
            continue

        df = df.sort_values("frame_idx").reset_index(drop=True)
        if len(df) != FRAME_COUNT:
            print(f"[건너뜀] {csv_path.name}: {FRAME_COUNT}프레임이 아니라 {len(df)}프레임입니다.")
            continue

        sequence = df[columns].astype("float32").to_numpy()
        if sequence.shape != (FRAME_COUNT, FEATURE_COUNT):
            print(f"[건너뜀] {csv_path.name}: shape {sequence.shape}")
            continue

        labels.append(str(df["label"].iloc[0]))
        sequences.append(sequence)
        used_files.append(csv_path)

    if not sequences:
        raise ValueError(f"학습 가능한 CSV가 없습니다: {csv_dir}")

    return np.stack(sequences), np.array(labels), used_files


def build_model(num_classes: int) -> tf.keras.Model:
    """2단 LSTM, Dropout, Dense, softmax 구조의 분류 모델을 만든다."""
    model = Sequential(
        [
            LSTM(128, return_sequences=True, input_shape=(FRAME_COUNT, FEATURE_COUNT)),
            Dropout(0.3),
            LSTM(64),
            Dropout(0.3),
            Dense(64, activation="relu"),
            Dropout(0.2),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MediaPipe Holistic 수어 CSV로 LSTM 모델을 학습합니다.")
    parser.add_argument("--data-dir", required=True, type=Path, help="CSV 파일들이 들어있는 폴더")
    parser.add_argument("--out-dir", default=Path("trained_model"), type=Path, help="모델과 라벨 매핑 저장 폴더")
    parser.add_argument("--epochs", default=100, type=int)
    parser.add_argument("--batch-size", default=16, type=int)
    parser.add_argument("--test-size", default=0.2, type=float)
    parser.add_argument("--seed", default=42, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    x, label_strings, used_files = load_dataset(args.data_dir)
    print(f"로드 완료: {len(used_files)}개 시퀀스, 입력 shape={x.shape}")

    label_encoder = LabelEncoder()
    y_int = label_encoder.fit_transform(label_strings)
    y = to_categorical(y_int, num_classes=len(label_encoder.classes_))

    if len(label_encoder.classes_) < 2:
        raise ValueError("최소 2개 이상의 라벨이 필요합니다.")

    label_counts = pd.Series(label_strings).value_counts()
    num_classes = len(label_encoder.classes_)
    n_test = int(np.ceil(len(label_strings) * args.test_size))
    n_train = len(label_strings) - n_test
    can_stratify = bool((label_counts >= 2).all() and n_test >= num_classes and n_train >= num_classes)
    if not can_stratify:
        raise ValueError(
            "stratify 분리를 하려면 각 라벨 샘플이 최소 2개 이상이고, "
            "train/test 양쪽에 모든 라벨이 들어갈 만큼 데이터가 필요합니다."
        )

    x_train, x_test, y_train, y_test, y_train_int, y_test_int = train_test_split(
        x,
        y,
        y_int,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y_int if can_stratify else None,
    )

    model = build_model(num_classes=len(label_encoder.classes_))
    checkpoint_path = args.out_dir / "best_sign_lstm.keras"
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True),
        ModelCheckpoint(checkpoint_path, monitor="val_loss", save_best_only=True),
    ]

    model.fit(
        x_train,
        y_train,
        validation_split=0.2,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"테스트 loss={test_loss:.4f}, accuracy={test_acc:.4f}")

    pred_prob = model.predict(x_test, verbose=0)
    pred_int = np.argmax(pred_prob, axis=1)
    print(
        classification_report(
            y_test_int,
            pred_int,
            labels=np.arange(len(label_encoder.classes_)),
            target_names=label_encoder.classes_,
            zero_division=0,
        )
    )

    final_model_path = args.out_dir / "sign_lstm_final.keras"
    model.save(final_model_path)

    label_map = {str(index): label for index, label in enumerate(label_encoder.classes_)}
    with (args.out_dir / "label_map.json").open("w", encoding="utf-8") as f:
        json.dump(label_map, f, ensure_ascii=False, indent=2)

    print(f"최고 모델 저장: {checkpoint_path}")
    print(f"최종 모델 저장: {final_model_path}")
    print(f"라벨 매핑 저장: {args.out_dir / 'label_map.json'}")
    print("TensorFlow.js 변환 예시:")
    print(f"tensorflowjs_converter --input_format=keras {final_model_path} {args.out_dir / 'tfjs_model'}")


if __name__ == "__main__":
    main()
