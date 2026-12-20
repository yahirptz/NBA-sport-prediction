"""Local OCR only, with a replay-safe image fingerprint."""
from hashlib import sha256
from io import BytesIO, StringIO
import csv
import json
import platform
import shutil
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from src.phase53.store import KINDS, _leg, _market_position, dollars

MAX_UPLOAD = 12 * 1024 * 1024
MAX_PIXELS = 18_000_000
VISION = """
#import <Foundation/Foundation.h>
#import <Vision/Vision.h>
#include <stdio.h>

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc != 2) return 1;
        NSURL *file = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
        VNRecognizeTextRequest *request = [[VNRecognizeTextRequest alloc] init];
        request.recognitionLevel = VNRequestTextRecognitionLevelAccurate;
        request.usesCPUOnly = YES;
        VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithURL:file options:@{}];
        if (![handler performRequests:@[request] error:nil]) return 2;
        for (VNRecognizedTextObservation *observation in request.results) {
            NSString *line = [observation topCandidates:1].firstObject.string;
            if (line) puts(line.UTF8String);
        }
        return 0;
    }
}
"""


def csv_records(content):
    """Preview exported slips and positions without posting uploaded payments."""
    if not content or len(content) > 4 * 1024 * 1024:
        raise ValueError("Choose a CourtPredict CSV export up to 4 MB.")
    try:
        reader = csv.DictReader(StringIO(content.decode("utf-8-sig"), newline=""))
        required = {"id", "platform", "sport", "kind", "placed_at", "stake_cents", "legs"}
        if not required <= set(reader.fieldnames or ()):
            raise ValueError("Required columns are missing.")
        records = []
        for row in reader:
            if len(records) >= 500:
                raise ValueError("Import up to 500 records at a time.")
            legs = json.loads(row["legs"])
            sport, kind = row.get("sport"), row.get("kind")
            if (not (row["id"] and row["platform"] and row["placed_at"] and sport)
                    or kind not in KINDS | {"prediction_market"}):
                raise ValueError("Check the wager identity, sport, and record type.")
            stake = int(row["stake_cents"])
            if stake <= 0 or not isinstance(legs, list) or not all(isinstance(leg, dict) for leg in legs):
                raise ValueError("Check the recorded stake and selections.")
            unit = int(row["unit_cents"]) if row.get("unit_cents") else None
            if unit is not None and unit < 1:
                raise ValueError("Check the original unit size.")
            potential = int(row["potential_total_cents"]) if row.get("potential_total_cents") else None
            if potential is not None and potential < 0:
                raise ValueError("Check the recorded potential payout.")
            record = {key: row.get(key) or None for key in ("platform", "sport", "kind", "placed_at", "odds",
                                                           "multiplier", "event_date")} | {
                "legs": [_leg(leg, sport.upper()) for leg in legs], "stake": dollars(stake),
                "external_id": row["id"], "recorded_unit_cents": unit,
                "potential_total": dollars(potential) if potential is not None else None,
            }
            for field in ("entered_at", "wager_date", "calendar_date"):
                if field in row:
                    record[field] = row[field] or None
            if kind == "prediction_market":
                position = json.loads(row.get("market_position") or "null")
                if (legs or not isinstance(position, dict) or type(position.get("total_cost_cents")) is not int
                        or position["total_cost_cents"] != stake):
                    raise ValueError("Check the position details and acquisition cost.")
                fields = ("title", "side", "entry_price", "quantity", "market_reference")
                record["market_position"] = _market_position(record | {"market_position": {
                    key: position.get(key) for key in fields
                }})
            records.append(record)
    except (UnicodeError, csv.Error, ValueError, TypeError, KeyError) as error:
        raise ValueError("The file does not contain readable CourtPredict wager records.") from error
    return records


def recognize(content):
    if not 0 < len(content) <= MAX_UPLOAD:
        raise ValueError("Upload an image of up to 12 MB.")
    try:
        with Image.open(BytesIO(content)) as image:
            if image.format not in {"PNG", "JPEG", "WEBP"} or image.width * image.height > MAX_PIXELS:
                raise ValueError("Choose a PNG, JPEG, or WebP image under 18 megapixels.")
            image.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise ValueError("The uploaded file is not a readable image.") from None
    fingerprint = sha256(content).hexdigest()
    with TemporaryDirectory(prefix="courtpredict-ocr-") as folder:
        root = Path(folder)
        path = root / "slip.png"
        with Image.open(BytesIO(content)) as image:
            frame = ImageOps.exif_transpose(image).convert("RGBA")
            scale = min(2, 1000 / frame.width, (MAX_PIXELS / (frame.width * frame.height)) ** .5)
            if scale > 1:
                frame = frame.resize((round(frame.width * scale), round(frame.height * scale)), Image.Resampling.LANCZOS)
            background = Image.new("RGB", frame.size, "white")
            background.paste(frame, mask=frame.getchannel("A"))
            background.save(path)
        if executable := shutil.which("tesseract"):
            command, engine = [executable, str(path), "stdout", "--psm", "6"], "Tesseract"
        elif platform.system() == "Darwin" and (executable := shutil.which("clang")):
            script, binary = root / "read.m", root / "vision-ocr"
            script.write_text(VISION, encoding="utf-8")
            try:
                subprocess.run([executable, "-fobjc-arc", "-framework", "Foundation", "-framework", "Vision",
                                str(script), "-o", str(binary)], capture_output=True, timeout=20, check=True)
            except (OSError, subprocess.SubprocessError):
                return {"fingerprint": fingerprint, "text": "", "engine": "Apple Vision",
                        "warning": "The local OCR helper could not start. Enter the slip text manually."}
            command, engine = [str(binary), str(path)], "Apple Vision"
        else:
            return {"fingerprint": fingerprint, "text": "", "engine": None, "warning": "Local OCR is unavailable. Enter the slip text manually."}
        try:
            result = subprocess.run(command, capture_output=True, timeout=40, check=True, text=True)
        except (OSError, subprocess.SubprocessError):
            return {"fingerprint": fingerprint, "text": "", "engine": engine, "warning": "Local OCR could not read the image. Enter the slip text manually."}
    output = result.stdout.strip()
    return {"fingerprint": fingerprint, "text": output[:12000], "engine": engine, "truncated": len(output) > 12000,
            "warning": "Review every extracted field before saving."}
