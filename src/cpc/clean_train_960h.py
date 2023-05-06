import os
import argparse
import torchaudio
import glob


def main(folder_to_check):
    audios_paths = glob.glob(f"{folder_to_check}/*/*/*")
    errors = 0
    for path in audios_paths:
        try: 
             _ = torchaudio.load(path)
        except RuntimeError:
            errors += 1
            os.remove(path)
    print(errors, " deleted files")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True)
    args = parser.parse_args()
    main(args.folder)
