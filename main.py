import cv2
import time
import argparse
from pathlib import Path
from ultralytics import YOLO


class ObjectDetector:

    def __init__(
        self,
        model_path,
        confidence=0.4,
        target_class=None
    ):

        self.model = YOLO(model_path)

        self.conf = confidence

        self.target_class = target_class

        self.class_names = self.model.names

    ##############################################################

    def draw_results(self, frame, results):

        detections = results[0]

        count = 0

        for box in detections.boxes:

            cls = int(box.cls)

            conf = float(box.conf)

            label = self.class_names[cls]

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if (
                self.target_class is not None
                and
                label == self.target_class
            ):
                count += 1

            color = (0,255,0)

            cv2.rectangle(
                frame,
                (x1,y1),
                (x2,y2),
                color,
                2
            )

            text = f"{label} {conf:.2f}"

            cv2.putText(
                frame,
                text,
                (x1,y1-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

        return frame, count

    ##############################################################

    def process(self, source, output=None):

        cap = cv2.VideoCapture(source)

        if not cap.isOpened():

            print("Cannot open source")

            return

        writer = None

        if output is not None:

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            writer = cv2.VideoWriter(
                output,
                fourcc,
                fps,
                (width,height)
            )

        prev_time = time.time()

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            results = self.model(
                frame,
                conf=self.conf,
                verbose=False
            )

            frame, count = self.draw_results(frame, results)

            current = time.time()

            fps = 1 / (current - prev_time)

            prev_time = current

            cv2.putText(
                frame,
                f"FPS : {fps:.1f}",
                (20,35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255,0,0),
                2
            )

            if self.target_class:

                cv2.putText(
                    frame,
                    f"{self.target_class}: {count}",
                    (20,70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0,0,255),
                    2
                )

            cv2.imshow("YOLO Detection", frame)

            if writer:

                writer.write(frame)

            key = cv2.waitKey(1)

            if key == ord("q"):

                break

        cap.release()

        if writer:

            writer.release()

        cv2.destroyAllWindows()


##############################################################

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["camera","video"],
        required=True
    )

    parser.add_argument(
        "--model",
        default="best.pt"
    )

    parser.add_argument(
        "--source",
        default="input/sample.mp4"
    )

    parser.add_argument(
        "--output",
        default="output/output.mp4"
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.4
    )

    parser.add_argument(
        "--count",
        default=None,
        help="Class name to count"
    )

    args = parser.parse_args()

    detector = ObjectDetector(
        args.model,
        args.conf,
        args.count
    )

    if args.mode == "camera":

        detector.process(0)

    else:

        Path("output").mkdir(exist_ok=True)

        detector.process(
            args.source,
            args.output
        )


if __name__ == "__main__":

    main()