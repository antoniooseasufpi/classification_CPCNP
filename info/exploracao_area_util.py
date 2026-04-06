#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import struct
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@dataclass
class SliceMetrics:
    split: str
    cancer_type: str
    patient_id: str
    file_name: str
    rel_path: str
    width: int
    height: int
    threshold: int
    useful_pixels: int
    useful_pct_patch: float
    bbox_xmin: int | None
    bbox_ymin: int | None
    bbox_xmax: int | None
    bbox_ymax: int | None
    bbox_width: int
    bbox_height: int
    bbox_area: int
    bbox_pct_patch: float
    bbox_fill_pct: float
    bbox_max_side: int


def parse_args() -> argparse.Namespace:
    base_dir = Path(__file__).resolve().parents[2]
    default_dataset = base_dir / "dataset"
    default_output = Path(__file__).resolve().parent / "analysis_outputs"

    parser = argparse.ArgumentParser(
        description=(
            "Analisa a area util das fatias PNG do dataset. "
            "Considera como area util os pixels com intensidade acima do limiar."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=default_dataset,
        help=f"Raiz do dataset (default: {default_dataset})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output,
        help=f"Diretorio de saida (default: {default_output})",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=1,
        help="Limiar minimo para considerar um pixel como area util (default: 1).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=15,
        help="Quantidade de exemplos extremos no resumo (default: 15).",
    )
    return parser.parse_args()


def iter_png_files(dataset_root: Path) -> Iterable[Path]:
    for split_dir in sorted(p for p in dataset_root.iterdir() if p.is_dir()):
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            for patient_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
                yield from sorted(patient_dir.glob("*.png"))


def read_png_metrics(path: Path, threshold: int) -> tuple[int, int, int, tuple[int, int, int, int] | None]:
    with path.open("rb") as handle:
        data = handle.read()

    if data[:8] != PNG_SIGNATURE:
        raise ValueError(f"Arquivo nao eh um PNG valido: {path}")

    width = height = None
    bit_depth = color_type = compression_method = filter_method = interlace_method = None
    idat_parts: list[bytes] = []

    offset = 8
    data_len = len(data)

    while offset < data_len:
        if offset + 8 > data_len:
            raise ValueError(f"PNG truncado: {path}")

        length = struct.unpack(">I", data[offset : offset + 4])[0]
        chunk_type = data[offset + 4 : offset + 8]
        chunk_data_start = offset + 8
        chunk_data_end = chunk_data_start + length
        chunk_crc_end = chunk_data_end + 4

        if chunk_crc_end > data_len:
            raise ValueError(f"Chunk truncado em {path}")

        chunk_data = data[chunk_data_start:chunk_data_end]

        if chunk_type == b"IHDR":
            (
                width,
                height,
                bit_depth,
                color_type,
                compression_method,
                filter_method,
                interlace_method,
            ) = struct.unpack(">IIBBBBB", chunk_data)
        elif chunk_type == b"IDAT":
            idat_parts.append(chunk_data)
        elif chunk_type == b"IEND":
            break

        offset = chunk_crc_end

    if width is None or height is None:
        raise ValueError(f"IHDR ausente em {path}")

    if bit_depth != 8 or color_type != 0:
        raise ValueError(
            f"Formato nao suportado em {path}: bit_depth={bit_depth}, color_type={color_type}"
        )
    if compression_method != 0 or filter_method != 0 or interlace_method != 0:
        raise ValueError(f"PNG usa um formato nao suportado em {path}")

    compressed = b"".join(idat_parts)
    decompressed = zlib.decompress(compressed)

    row_size = width
    expected_len = height * (1 + row_size)
    if len(decompressed) != expected_len:
        raise ValueError(
            f"Tamanho inesperado apos descompressao em {path}: "
            f"{len(decompressed)} != {expected_len}"
        )

    useful_pixels = 0
    min_x = width
    min_y = height
    max_x = -1
    max_y = -1

    prev_row = bytearray(row_size)
    cursor = 0

    for y in range(height):
        filter_type = decompressed[cursor]
        cursor += 1
        row_data = decompressed[cursor : cursor + row_size]
        cursor += row_size

        row = bytearray(row_size)

        if filter_type == 0:
            row[:] = row_data
        elif filter_type == 1:
            for x in range(row_size):
                left = row[x - 1] if x > 0 else 0
                row[x] = (row_data[x] + left) & 0xFF
        elif filter_type == 2:
            for x in range(row_size):
                row[x] = (row_data[x] + prev_row[x]) & 0xFF
        elif filter_type == 3:
            for x in range(row_size):
                left = row[x - 1] if x > 0 else 0
                up = prev_row[x]
                row[x] = (row_data[x] + ((left + up) // 2)) & 0xFF
        elif filter_type == 4:
            for x in range(row_size):
                left = row[x - 1] if x > 0 else 0
                up = prev_row[x]
                up_left = prev_row[x - 1] if x > 0 else 0
                row[x] = (row_data[x] + paeth_predictor(left, up, up_left)) & 0xFF
        else:
            raise ValueError(f"Filtro PNG nao suportado ({filter_type}) em {path}")

        for x, value in enumerate(row):
            if value >= threshold:
                useful_pixels += 1
                if x < min_x:
                    min_x = x
                if y < min_y:
                    min_y = y
                if x > max_x:
                    max_x = x
                if y > max_y:
                    max_y = y

        prev_row = row

    if useful_pixels == 0:
        return width, height, 0, None

    return width, height, useful_pixels, (min_x, min_y, max_x, max_y)


def paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])

    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(ordered[lo])

    frac = pos - lo
    return float(ordered[lo] * (1 - frac) + ordered[hi] * frac)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def format_examples(rows: list[SliceMetrics], metric_name: str, top_k: int) -> list[str]:
    sorted_rows = sorted(rows, key=lambda item: getattr(item, metric_name), reverse=True)
    lines = []
    for row in sorted_rows[:top_k]:
        lines.append(
            " | ".join(
                [
                    f"{getattr(row, metric_name)}",
                    row.split,
                    row.cancer_type,
                    row.patient_id,
                    row.file_name,
                    f"useful={row.useful_pixels}",
                    f"useful_pct={row.useful_pct_patch:.4f}",
                    f"bbox={row.bbox_width}x{row.bbox_height}",
                    f"bbox_fill={row.bbox_fill_pct:.4f}",
                ]
            )
        )
    return lines


def write_csv(csv_path: Path, rows: list[SliceMetrics]) -> None:
    fieldnames = [
        "split",
        "cancer_type",
        "patient_id",
        "file_name",
        "rel_path",
        "width",
        "height",
        "threshold",
        "useful_pixels",
        "useful_pct_patch",
        "bbox_xmin",
        "bbox_ymin",
        "bbox_xmax",
        "bbox_ymax",
        "bbox_width",
        "bbox_height",
        "bbox_area",
        "bbox_pct_patch",
        "bbox_fill_pct",
        "bbox_max_side",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def build_group_key(row: SliceMetrics) -> tuple[str, str]:
    return row.split, row.cancer_type


def main() -> int:
    args = parse_args()

    dataset_root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset nao encontrado: {dataset_root}")

    rows: list[SliceMetrics] = []
    patients_by_group: dict[tuple[str, str], set[str]] = defaultdict(set)
    counts_by_group: Counter[tuple[str, str]] = Counter()

    png_files = list(iter_png_files(dataset_root))
    if not png_files:
        raise FileNotFoundError(f"Nenhum PNG encontrado em {dataset_root}")

    patch_area_reference = None

    for png_path in png_files:
        rel_parts = png_path.relative_to(dataset_root).parts
        if len(rel_parts) < 4:
            raise ValueError(f"Estrutura inesperada de caminho: {png_path}")

        split, cancer_type, patient_id, file_name = rel_parts[:4]

        width, height, useful_pixels, bbox = read_png_metrics(png_path, args.threshold)
        patch_area = width * height

        if patch_area_reference is None:
            patch_area_reference = patch_area

        if bbox is None:
            bbox_xmin = bbox_ymin = bbox_xmax = bbox_ymax = None
            bbox_width = bbox_height = bbox_area = bbox_max_side = 0
            bbox_pct_patch = bbox_fill_pct = 0.0
        else:
            bbox_xmin, bbox_ymin, bbox_xmax, bbox_ymax = bbox
            bbox_width = bbox_xmax - bbox_xmin + 1
            bbox_height = bbox_ymax - bbox_ymin + 1
            bbox_area = bbox_width * bbox_height
            bbox_max_side = max(bbox_width, bbox_height)
            bbox_pct_patch = bbox_area / patch_area
            bbox_fill_pct = useful_pixels / bbox_area if bbox_area else 0.0

        row = SliceMetrics(
            split=split,
            cancer_type=cancer_type,
            patient_id=patient_id,
            file_name=file_name,
            rel_path=str(png_path.relative_to(dataset_root)),
            width=width,
            height=height,
            threshold=args.threshold,
            useful_pixels=useful_pixels,
            useful_pct_patch=useful_pixels / patch_area,
            bbox_xmin=bbox_xmin,
            bbox_ymin=bbox_ymin,
            bbox_xmax=bbox_xmax,
            bbox_ymax=bbox_ymax,
            bbox_width=bbox_width,
            bbox_height=bbox_height,
            bbox_area=bbox_area,
            bbox_pct_patch=bbox_pct_patch,
            bbox_fill_pct=bbox_fill_pct,
            bbox_max_side=bbox_max_side,
        )
        rows.append(row)

        group_key = build_group_key(row)
        patients_by_group[group_key].add(patient_id)
        counts_by_group[group_key] += 1

    csv_path = output_dir / f"area_util_por_fatia_thr_{args.threshold}.csv"
    write_csv(csv_path, rows)

    useful_pixels_all = [row.useful_pixels for row in rows]
    useful_pct_all = [row.useful_pct_patch for row in rows]
    bbox_side_all = [row.bbox_max_side for row in rows]
    bbox_pct_all = [row.bbox_pct_patch for row in rows]
    bbox_fill_all = [row.bbox_fill_pct for row in rows]

    thresholds_to_track = [150, 175, 200, 210, 220, 225]
    useful_ratio_levels = [0.10, 0.20, 0.30, 0.40, 0.50]

    summary_lines = [
        "ANALISE EXPLORATORIA DA AREA UTIL",
        f"dataset_root: {dataset_root}",
        f"output_csv: {csv_path}",
        f"threshold: {args.threshold}",
        f"total_fatias: {len(rows)}",
        f"patch_area: {patch_area_reference}",
        "",
        "[resumo_global]",
        f"useful_pixels_mean: {mean(useful_pixels_all):.2f}",
        f"useful_pixels_median: {percentile(useful_pixels_all, 0.50):.2f}",
        f"useful_pixels_p90: {percentile(useful_pixels_all, 0.90):.2f}",
        f"useful_pixels_p95: {percentile(useful_pixels_all, 0.95):.2f}",
        f"useful_pixels_p99: {percentile(useful_pixels_all, 0.99):.2f}",
        f"useful_pct_mean: {mean(useful_pct_all):.4f}",
        f"useful_pct_median: {percentile(useful_pct_all, 0.50):.4f}",
        f"useful_pct_p90: {percentile(useful_pct_all, 0.90):.4f}",
        f"useful_pct_p95: {percentile(useful_pct_all, 0.95):.4f}",
        f"useful_pct_p99: {percentile(useful_pct_all, 0.99):.4f}",
        f"bbox_side_mean: {mean(bbox_side_all):.2f}",
        f"bbox_side_median: {percentile(bbox_side_all, 0.50):.2f}",
        f"bbox_side_p90: {percentile(bbox_side_all, 0.90):.2f}",
        f"bbox_side_p95: {percentile(bbox_side_all, 0.95):.2f}",
        f"bbox_side_p99: {percentile(bbox_side_all, 0.99):.2f}",
        f"bbox_pct_mean: {mean(bbox_pct_all):.4f}",
        f"bbox_pct_p95: {percentile(bbox_pct_all, 0.95):.4f}",
        f"bbox_fill_mean: {mean(bbox_fill_all):.4f}",
        f"bbox_fill_median: {percentile(bbox_fill_all, 0.50):.4f}",
        "",
        "[fatias_com_bbox_grande]",
    ]

    for side_threshold in thresholds_to_track:
        count = sum(1 for row in rows if row.bbox_max_side >= side_threshold)
        pct = count / len(rows)
        summary_lines.append(f"bbox_side_ge_{side_threshold}: {count} ({pct:.4f})")

    summary_lines.append("")
    summary_lines.append("[fatias_com_area_util_relevante]")
    for useful_ratio in useful_ratio_levels:
        count = sum(1 for row in rows if row.useful_pct_patch >= useful_ratio)
        pct = count / len(rows)
        summary_lines.append(f"useful_pct_ge_{useful_ratio:.2f}: {count} ({pct:.4f})")

    summary_lines.append("")
    summary_lines.append("[resumo_por_split_e_classe]")

    group_keys = sorted(counts_by_group.keys())
    for group_key in group_keys:
        split, cancer_type = group_key
        group_rows = [row for row in rows if build_group_key(row) == group_key]
        useful_group = [row.useful_pct_patch for row in group_rows]
        bbox_group = [row.bbox_max_side for row in group_rows]
        summary_lines.append(
            " | ".join(
                [
                    split,
                    cancer_type,
                    f"fatias={len(group_rows)}",
                    f"pacientes={len(patients_by_group[group_key])}",
                    f"useful_pct_mean={mean(useful_group):.4f}",
                    f"useful_pct_p95={percentile(useful_group, 0.95):.4f}",
                    f"bbox_side_p95={percentile(bbox_group, 0.95):.2f}",
                ]
            )
        )

    summary_lines.append("")
    summary_lines.append("[top_bbox_max_side]")
    summary_lines.extend(format_examples(rows, "bbox_max_side", args.top_k))

    summary_lines.append("")
    summary_lines.append("[top_useful_pixels]")
    summary_lines.extend(format_examples(rows, "useful_pixels", args.top_k))

    summary_lines.append("")
    summary_lines.append("[top_bbox_fill_pct]")
    summary_lines.extend(format_examples(rows, "bbox_fill_pct", args.top_k))

    summary_path = output_dir / f"resumo_area_util_thr_{args.threshold}.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print(f"Analise concluida: {len(rows)} fatias")
    print(f"CSV: {csv_path}")
    print(f"Resumo: {summary_path}")
    print(f"useful_pct_p95: {percentile(useful_pct_all, 0.95):.4f}")
    print(f"bbox_side_p95: {percentile(bbox_side_all, 0.95):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
