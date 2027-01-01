# Check the article PDFs or export them from the matching LaTeX archive.
import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARTICLE = ROOT / "figures/article"
LAYOUT = ROOT / "scripts/figures/article_layout"
PDFS = {
    "main/figure_1.pdf": (
        "6b74776150e23d799357048876b165aa398884c42ea9392c17d79e75d48a818d"
    ),
    "main/figure_2_homologue_effects.pdf": (
        "5c704140523a349e2318229e0abc82503650e2ed843344c5e31db4b27944274f"
    ),
    "main/figure_3_representation_comparison.pdf": (
        "0ea6b69f62ea6472c885e5c0597e33a153294d302c4817d31686792bfec15a1e"
    ),
    "main/figure_4_cross_protein_prediction.pdf": (
        "c10c7a50d2210cc78bd89d69fd1c22ba05e628ddf8bd7b5421024731b8a53312"
    ),
    "main/figure_5_model_differences.pdf": (
        "f730033d3157c72c023b9d0286fb64b4a97ae6ee19ae53e08f947299ee5b452a"
    ),
    "main/figure_6_conditions.pdf": (
        "bf95e040b9ea583ade88d910b4bf2644e93a031061c0ebc6f4eeb8d9d99106a9"
    ),
    "supplementary/S10_biological_associations.pdf": (
        "4ce0b4173300fbda79b7e34cb34dbe2ad39f87e287230cd3b497b15b3caaa0f5"
    ),
    "supplementary/S11_condition_concentration.pdf": (
        "4b2b9b306a8c17ff36b1ccca2f9a2e823814c0b444b9a5bb40738e0f224efe83"
    ),
    "supplementary/S12_source_position_predictions.pdf": (
        "e342e34a64b7d922e3303e022134de89f35385752ca3cbfc7c19b7f87b00a702"
    ),
    "supplementary/S1_condition_score_distributions.pdf": (
        "075236c1913186189ce6dcca49ea1b1983dd1bf0eb13aacf44696dd8ac7acaf4"
    ),
    "supplementary/S2_partition_sizes.pdf": (
        "7d6bb07dea0d0efbe35d9ab8d50f9565e3ee58f6fe1beb940fd391f22235dae2"
    ),
    "supplementary/S3_baseline_selection.pdf": (
        "70b8c4429adc2c95c1f4a9fbd7ae28bbfa2c10f05330759ceafc7701c80c83e6"
    ),
    "supplementary/S4_sequence_models.pdf": (
        "2d500619a6c6c24bc1ac75ce6542695106a01d67439406f08b049a56c86d51ad"
    ),
    "supplementary/S5_graph_training.pdf": (
        "1061d202d90627884cfc04cbd25f1dc0ee2a19fa3308aa030ea38a1bba6042a4"
    ),
    "supplementary/S6_seed_stability.pdf": (
        "5254cc8e9b17929ce16fb27123f9f015c7764bd2e06d3077b5f71ef00383b98f"
    ),
    "supplementary/S7_extended_epoch.pdf": (
        "ded394cd48315c95f2a2bd930e3fbbf1f97a3ed4ad30081f3ddc3d7e327e321b"
    ),
    "supplementary/S8_rank_agreement.pdf": (
        "9b23ed5c28fe1c2e8f7f0eb3cc671c680dcdad58a5779f5b88e79fdbc01ec581"
    ),
    "supplementary/S9_sequence_structure.pdf": (
        "c7a33a81ed29b578f5ce7598177df240c820be86d782c7b8b6b6b62a610912eb"
    ),
}
SOURCES = {
    "figures/components/figure_2/A_equivalent_substitution_effects.pdf": (
        "1a466d31d65609bbe12c71573e9a30baf522f319f78c7563697ee2eebeec5bcd"
    ),
    "figures/components/figure_2/D_position_level_difference.pdf": (
        "a3988f43f85a767a800bc15524a049bed3b066d40eb4f37c559418d10e738c12"
    ),
    "figures/components/figure_6/C_concentration_transfer.pdf": (
        "7ac01ef231478c0123e4be305c433d453492d5f44f146b71e469dc136b0e371c"
    ),
    "figures/supplementary/S4_sequence_model_comparison.pdf": (
        "46ac6e53dee393202cdadcb15fed09bd75d402a91645c075a245f299dab0074d"
    ),
    "scripts/figures/article_layout/S4_sequence_models.tex": (
        "98acc4d352c4984fdfeeee3e6266b4a327047703b928da7f9b33fe659dd41ab5"
    ),
    "scripts/figures/article_layout/S8_rank_agreement.tex": (
        "22557b5d5a4c53f095018ac7d0a91a70091ff42ed331bcbd32d87379581074d7"
    ),
    "scripts/figures/article_layout/figure_2_homologue_effects.tex": (
        "a2050bcfe44bda8fea767d93537603b912da9f8980886adfe5bee8631cdb3d58"
    ),
    "scripts/figures/article_layout/figure_6_conditions.tex": (
        "8a616c474e6abe966fbdc2b44f8b109da670dcbf5a9ab5a2298ab16aeaeb0b7a"
    ),
    "scripts/figures/article_layout/style.tex": (
        "c20459730c73d6088ce9be489444f58be9445f0cc6e85280c2fd0edab5ba5aaf"
    ),
}


def valid_file(path, sha):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or linked file {path.name}.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Different file version for {path.name}.")


def check_figures():
    names = {p.relative_to(ARTICLE).as_posix() for p in ARTICLE.rglob("*.pdf")}
    if ARTICLE.is_symlink() or names != set(PDFS):
        raise ValueError("The article requires six main and 12 supplementary PDFs.")
    for name, sha in PDFS.items():
        path = ARTICLE / name
        if path.parent.is_symlink():
            raise ValueError("Linked figure directory.")
        valid_file(path, sha)
    print("Checked 18 article PDFs against the recorded SHA-256 values.")


def fresh_directory(path):
    if path.exists() or path.is_symlink():
        raise ValueError("Use a new directory to preserve existing files.")
    path.parent.mkdir(parents=True, exist_ok=True)


def export(archive, target):
    fresh_directory(target)
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        dest = Path(scratch) / "article"
        with zipfile.ZipFile(archive) as z:
            names = [n for n in z.namelist() if n.lower().endswith(".pdf")]
            if len(names) != 18 or set(names) != {"figures/" + n for n in PDFS}:
                raise ValueError("Unexpected list of PDFs in the archive.")
            for name, sha in PDFS.items():
                info = z.getinfo("figures/" + name)
                if info.file_size > 2_000_000:
                    raise ValueError(f"Oversized file {name}.")
                path = dest / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(z.read(info))
                valid_file(path, sha)
        fresh_directory(target)
        dest.rename(target)
    print("Exported 18 verified PDFs.")


def typeset(target):
    fresh_directory(target)
    engine = shutil.which("pdflatex")
    if not engine:
        raise ValueError("The four editable layouts require pdfLaTeX.")
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        work = Path(scratch)
        out = work / "output"
        out.mkdir()
        for src, sha in SOURCES.items():
            path = ROOT / src
            valid_file(path, sha)
            dest = work / (path.name if path.suffix == ".tex" else src)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
        for tex in sorted(work.glob("*.tex")):
            if tex.name == "style.tex":
                continue
            command = [
                engine,
                "-no-shell-escape",
                "-interaction=nonstopmode",
                "-halt-on-error",
                tex.name,
            ]
            result = subprocess.run(command, cwd=work, capture_output=True, check=False)
            if result.returncode:
                print(result.stdout.decode("utf-8", "replace")[-700:])
                raise ValueError(f"Could not typeset {tex.name}.")
            pdf = tex.with_suffix(".pdf")
            if not pdf.read_bytes().startswith(b"%PDF-"):
                raise ValueError(f"No PDF output for {tex.name}.")
            shutil.copyfile(pdf, out / pdf.name)
        if len(list(out.glob("*.pdf"))) != 4:
            raise ValueError("Expected four typeset layouts.")
        fresh_directory(target)
        out.rename(target)
    print("Four proof layouts created. Article PDFs unchanged.")


def main():
    parser = argparse.ArgumentParser(description="Article figures")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--export", nargs=2, type=Path, metavar=("ZIP", "FOLDER"))
    group.add_argument("--typeset", type=Path, metavar="FOLDER")
    args = parser.parse_args()
    if args.export:
        export(*args.export)
    elif args.typeset:
        typeset(args.typeset)
    else:
        check_figures()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, zipfile.BadZipFile) as error:
        sys.exit(str(error))
