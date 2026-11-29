#!/bin/zsh
# Build run.py for the Kaggle kernel from code/scripts/insitu_chen2016.py (the analysis code is embedded unchanged;
# only the command-line entry point is replaced by one that finds the mounted dataset).
cd "${0:A:h}"
SRC=../../code/scripts/insitu_chen2016.py
MD5=$(md5 -q $SRC)
{
  sed '/^if __name__ == "__main__":/,$d' $SRC
  cat <<PY
# ---------------------------------------------------------------- Kaggle entry point (source md5 ${MD5})
if __name__ == "__main__":
    import glob, os, zipfile
    hits = glob.glob("/kaggle/input/**/questionnaire_reduced.csv", recursive=True)
    if not hits:
        os.system("find /kaggle/input -maxdepth 4 | head -50")
        raise SystemExit("questionnaire_reduced.csv not found under /kaggle/input")
    root = os.path.dirname(hits[0])
    data = root
    zips = glob.glob(os.path.join(root, "*.zip"))
    if zips and not glob.glob(os.path.join(root, "**", "*post_ICA_remove.txt"), recursive=True):
        data = "/kaggle/working/data"
        for z in zips:
            zipfile.ZipFile(z).extractall(data)
    print("data:", data, "| questionnaire:", hits[0], flush=True)
    sys.argv = [sys.argv[0], "--data", data, "--quest", hits[0], "--out", "/kaggle/working/results"]
    main()
PY
} > run.py
echo "run.py built from $SRC (md5 $MD5)"
