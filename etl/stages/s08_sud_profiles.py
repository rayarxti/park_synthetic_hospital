"""Build Park longitudinal charts or patient JSONL from synthetic seed profiles."""

import argparse
import json
import re
import sqlite3
from calendar import monthrange
from contextlib import closing
from datetime import date, datetime, time
from itertools import islice
from pathlib import Path

from etl.db import create_schema, get_connection

CRITERION_COUNT = 11
DEPARTMENT = "Substance Use Services"
CHIEF_COMPLAINT = "Substance use review"
INDEX_DATE = date(2025, 12, 1)
VISIT_TIME = time(9)
TARGET_MONTH = 13
DEFAULT_NOTE_MODEL = "vllm:Qwen/Qwen3.5-27B"


def validate_profile(record):
    """Return criterion labels in trajectory order, independent of JSON key order."""
    if not isinstance(record, dict):
        raise ValueError("Each profile must be a JSON object")
    for field in ("synthetic_id", "target_substance", "substance_subclass", "substance_name"):
        value = record[field]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a nonempty string")

    demographics = record["profile"]["demographics"]
    age = demographics["Age"]
    if type(age) is not int or not 12 <= age <= 89:
        raise ValueError("Age must be an integer from 12 to 89")
    if demographics["Sex"] not in ("Male", "Female"):
        raise ValueError("Sex must be Male or Female")
    if not isinstance(demographics["Race"], str):
        raise ValueError("Race must be a string")
    others = record["other_substances_used"]
    if not isinstance(others, list) or any(not isinstance(item, str) for item in others):
        raise ValueError("other_substances_used must be a list of strings")

    criteria = record["profile"]["dsm5_criteria"]
    if not isinstance(criteria, dict):
        raise ValueError("dsm5_criteria must be a JSON object")
    labels = {}
    for label in criteria:
        match = re.fullmatch(r"C([1-9]|10|11) - (.+)", label)
        if not match:
            raise ValueError(f"Invalid DSM-5 criterion label {label!r}")
        number = int(match[1])
        if number in labels:
            raise ValueError(f"Duplicate DSM-5 criterion C{number}")
        labels[number] = label
    if len(labels) != CRITERION_COUNT:
        raise ValueError("dsm5_criteria must contain C1 through C11")

    months, trajectory = record["visit_months"], record["trajectory"]
    if not isinstance(months, list) or not isinstance(trajectory, list):
        raise ValueError("visit_months and trajectory must be lists")
    if not months or len(months) != len(trajectory):
        raise ValueError("visit_months must have one trajectory row per visit")
    previous_month = 0
    for month, statuses in zip(months, trajectory):
        if type(month) is not int or not previous_month < month <= 12:
            raise ValueError("visit_months must increase strictly within months 1–12")
        if not isinstance(statuses, list) or len(statuses) != CRITERION_COUNT:
            raise ValueError("Each trajectory row must contain 11 criteria")
        if any(status is not None and type(status) is not bool for status in statuses):
            raise ValueError("Trajectory statuses must be true, false, or null")
        previous_month = month

    return [labels[number] for number in range(1, CRITERION_COUNT + 1)]


def visit_date(index_date, month):
    year_offset, month_index = divmod(index_date.month - 1 + month, 12)
    year, month = index_date.year + year_offset, month_index + 1
    return date(year, month, min(index_date.day, monthrange(year, month)[1]))


def iter_visits(record, labels, index_date):
    previous_month = 0
    for month, statuses in zip(record["visit_months"], record["trajectory"]):
        start_month = previous_month + 1
        interval = f"month {month}" if start_month == month else f"months {start_month}–{month}"
        hpi = [
            f"Target substance: {record['target_substance']} ({record['substance_name']}).",
            f"Simulated DSM-5 criterion statuses for {interval}:",
        ]
        for status, heading in ((True, "Endorsed"), (False, "Not endorsed"), (None, "Not assessed")):
            criteria = [label for label, value in zip(labels, statuses) if value is status]
            if criteria:
                hpi.append(f"{heading}: {', '.join(criteria)}.")
        yield visit_date(index_date, month), "\n".join(hpi)
        previous_month = month


def insert_chart(conn, record, labels, index_date):
    demographics = record["profile"]["demographics"]
    months = record["visit_months"]
    profile = {
        "name": f"Synthetic Patient {record['synthetic_id']}",
        "source": "nsduh_synthetic_profile",
        "index_date": index_date.isoformat(),
        **{key: record[key] for key in (
            "synthetic_id", "target_substance", "substance_subclass", "substance_name",
            "other_substances_used", "visit_months", "trajectory",
        )},
        "demographics": demographics,
        "dsm5_criteria": record["profile"]["dsm5_criteria"],
    }
    patient_id = conn.execute(
        """INSERT INTO longitudinal_patients (profile, age, sex, race_ethnicity, num_encounters)
           VALUES (?, ?, ?, ?, ?)""",
        (json.dumps(profile, ensure_ascii=False), demographics["Age"], demographics["Sex"][0],
         demographics["Race"], len(months)),
    ).lastrowid

    for order, (day, hpi) in enumerate(iter_visits(record, labels, index_date), start=1):
        encounter_date = day.isoformat()
        encounter_type = "outpatient" if order == 1 else "follow_up"
        sections = (("chief_complaint", CHIEF_COMPLAINT), ("hpi", hpi))
        note = (
            f"ENCOUNTER NOTE\nDate: {encounter_date}\nDepartment: {DEPARTMENT}\n"
            f"Visit Type: {encounter_type}\n\nCHIEF COMPLAINT:\n{sections[0][1]}\n\n"
            f"HISTORY OF PRESENT ILLNESS:\n{sections[1][1]}"
        )
        encounter_id = conn.execute(
            """INSERT INTO longitudinal_encounters
               (patient_id, encounter_date, encounter_type, chief_complaint, department,
                encounter_order, note_text, generation_method)
               VALUES (?, ?, ?, ?, ?, ?, ?, 'template')""",
            (patient_id, encounter_date, encounter_type, CHIEF_COMPLAINT, DEPARTMENT, order, note),
        ).lastrowid
        conn.executemany(
            """INSERT INTO encounter_ehr_sections
               (encounter_id, section_type, section_text, section_order) VALUES (?, ?, ?, ?)""",
            [(encounter_id, kind, body, position) for position, (kind, body) in enumerate(sections, 1)],
        )
    return len(months)


def iter_profiles(profiles_path):
    with profiles_path.open(encoding="utf-8-sig") as source:
        records = json.load(source)
    if not isinstance(records, list) or not records:
        raise ValueError("Profiles must be a nonempty JSON array")
    for position, record in enumerate(records, 1):
        try:
            labels = validate_profile(record)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Profile {position}: {exc}") from exc
        yield position, record, labels


def build_charts(profiles_path: Path, db_path: Path, index_date: date) -> tuple[int, int]:
    """Build a fresh database, rolling back the cohort if any input row fails."""

    db_path.parent.mkdir(parents=True, exist_ok=True)
    # Claim the output path exclusively before SQLite opens it.
    with db_path.open("xb"):
        pass
    try:
        with closing(get_connection(db_path)) as conn:
            create_schema(conn)
            seen_ids = set()
            encounter_count = 0
            with conn:
                for position, record, labels in iter_profiles(profiles_path):
                    synthetic_id = record["synthetic_id"]
                    if synthetic_id in seen_ids:
                        raise ValueError(f"Profile {position}: Duplicate synthetic_id {synthetic_id!r}")
                    seen_ids.add(synthetic_id)
                    encounter_count += insert_chart(conn, record, labels, index_date)
    except BaseException:
        db_path.unlink(missing_ok=True)
        raise
    return len(seen_ids), encounter_count


def annual_label(record):
    annual = record["profile"]["dsm5_criteria"].values()
    if any(status not in ("Yes", "No") for status in annual):
        raise ValueError("Annual dsm5_criteria responses must be Yes or No")
    count = sum(status == "Yes" for status in annual)
    severity = ("none", "mild", "moderate", "severe")[min(count // 2, 3)]
    return {"sud_substance": record["target_substance"] if count >= 2 else None, "severity": severity}


def patient_jsonl_record(patient_id, label, days, notes, index_date):
    """Format one training example with a separate annual target label."""
    visits = []
    for order, (day, note) in enumerate(zip(days, notes, strict=True), start=1):
        visit_time = datetime.combine(day, VISIT_TIME).isoformat(sep=" ")
        visits.append(f"Visit {order}:\nVisit time: {visit_time}\nVisit note {order}:\n{note}")
    return {
        "patient_id": patient_id,
        "success_flag": "FS",
        "history": "\n\n".join(visits),
        "label": label,
        "target_text": json.dumps(label, ensure_ascii=False, separators=(",", ":")),
        "target_visit_time": f"{visit_date(index_date, TARGET_MONTH).isoformat()} 00:00:00",
        "accepted_visit_count": len(visits),
    }


def build_patient_jsonl(
    profiles_path: Path, output_path: Path, index_date: date, *, render_notes=None,
) -> tuple[int, int]:
    """Write one JSONL row per input record, preserving order and repeated IDs."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output = output_path.open("x", encoding="utf-8", newline="\n")
    try:
        with output:
            encounter_count = 0
            profiles = iter_profiles(profiles_path)
            while batch := list(islice(profiles, 32)):
                patients = []
                drafts = []
                for position, record, labels in batch:
                    try:
                        label = annual_label(record)
                        days, histories = zip(*iter_visits(record, labels, index_date))
                    except ValueError as exc:
                        raise ValueError(f"Profile {position}: {exc}") from exc
                    age = record["profile"]["demographics"]["Age"]
                    drafts.extend(
                        f"{age}-year-old synthetic patient seen for substance use review.\n{hpi}"
                        for hpi in histories
                    )
                    patients.append((record["synthetic_id"], label, days))
                try:
                    notes = render_notes(drafts) if render_notes is not None else drafts
                    if len(notes) != len(drafts):
                        raise RuntimeError("Expected one note per visit.")
                except RuntimeError as exc:
                    raise RuntimeError(f"Profiles {batch[0][0]}–{position}: {exc}") from exc
                note_iter = iter(notes)
                for patient_id, label, days in patients:
                    patient = patient_jsonl_record(patient_id, label, days, islice(note_iter, len(days)), index_date)
                    output.write(json.dumps(patient, ensure_ascii=False) + "\n")
                encounter_count += len(notes)
    except BaseException:
        output_path.unlink(missing_ok=True)
        raise
    return position, encounter_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, required=True, help="Seed patients as a JSON array")
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--jsonl", type=Path, help="New patient JSONL output file")
    output.add_argument("--db", type=Path, help="New SQLite output database")
    parser.add_argument("--model", help=f"JSONL note backend: vllm:<model-id-or-path> or template (default: {DEFAULT_NOTE_MODEL})")
    parser.add_argument("--index-date", type=date.fromisoformat, default=INDEX_DATE,
                        help="Month-zero date in YYYY-MM-DD format (default: 2025-12-01)")
    args = parser.parse_args()
    if args.model is not None and args.db is not None:
        parser.error("--model is only supported with --jsonl")
    try:
        if args.jsonl is not None:
            path = args.jsonl
            model = args.model if args.model is not None else DEFAULT_NOTE_MODEL
            render_notes = None
            if model != "template":
                model_id = model.removeprefix("vllm:").strip()
                if not model.startswith("vllm:") or not model_id:
                    parser.error("--model must be template or vllm:<model-id-or-path>")
                from etl.stages.sud_note_vllm import VllmVisitNotes

                render_notes = VllmVisitNotes(model_id)
            patients, encounters = build_patient_jsonl(args.profiles, path, args.index_date, render_notes=render_notes)
        else:
            path = args.db
            patients, encounters = build_charts(args.profiles, path, args.index_date)
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Wrote {patients:,} patient records and {encounters:,} visits to {path}")


if __name__ == "__main__":
    main()
