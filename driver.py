# Nick Albergo
# Driver to run VBC using camera or recorded videos
# Gets parameters from config, options from config/CLI, and calls DataAnalyzer to collect statistics
import os
from pathlib import Path
import argparse
from typing import Optional, Tuple

from utils.data_analysis import DataAnalyzer
from config.config import mbc_params, lbc_params, Options
from config.sample_messages import hybrid_varied_lighting_messages
from core.vbc_core import VBCProcessor

# Driver class that holds options + parameters and calls VBC main loop and data analyzer
class Driver:
    def __init__(self):
        # Get options/file path from user
        self.file_path, self.options = parse_cli()
        # Current file name, if any, to extract expected results from message
        # Expects key to be included in file name
        self.current_file = ""

        if self.options.VERBOSE:
            print("Options:")
            print(self.options)
            print("\nParameters:")
            print(mbc_params)
            print(lbc_params)
            print()

        # Initialize MBC and/or LBC, depending on options
        # See config.py for parameter details
        self.vbcp = VBCProcessor(mbc_params, lbc_params, self.options, on_communication_end=self.get_vbc_data)
        
        # Initialize data analysis object
        output_folder = "data"  # This could be included in parse_cli, but setting it to data directory keeps it clean
        self.analyzer = DataAnalyzer(self.vbcp.mode_names, self.options.WRITE, output_folder)

        # Load expected message results if using provided sample messages
        # Expected to run this driver from top level (i.e. samples subdirectory is included in path)
        if "samples" in self.file_path:
            self.analyzer.load_expected(hybrid_varied_lighting_messages)

    # Callback that provides encoded message and statistics after ending TC signal is received 
    def get_vbc_data(self, mode_name: str, encoded_message: list, decoded_message: list, base_fps: float, roi_fps: float, color: str):
        self.analyzer.analyze(self.current_file, mode_name, encoded_message, base_fps, roi_fps)
        self.analyzer.print_statistics(mode_name, color, decoded_message)

    # Process a single mp4/webm video, calls main "run" functions from mbc.py
    def run(self):
        # Camera index
        if self.file_path.isdigit():
            self.file_path = int(self.file_path)
        # file path
        if type(self.file_path) == str:
            directory_path = self.file_path
            if os.path.isdir(directory_path):
                main_directory_path = Path(directory_path)
                
                for subdirectory in main_directory_path.iterdir():
                    if subdirectory.is_dir():
                        if self.options.VERBOSE:
                            print(f"Processing directory: {subdirectory}")
                        self.process_directory(subdirectory) 
                    else:
                        if not ('.webm' in str(subdirectory) or '.mp4' in str(subdirectory)):
                            if self.options.VERBOSE:
                                print(f"Invalid file: {subdirectory}")
                            continue
                        if self.options.VERBOSE:
                            print(f"Processing file: {subdirectory}")
                        self.process_video(subdirectory)
            else:
                self.process_video(directory_path)
        else:
            self.process_video(self.file_path)

        # Overall statistics across all messages
        for mode in range(self.vbcp.modes):
            mode_params = self.vbcp.vision_based_communication[mode].params
            vbc_stats = self.analyzer.package_statistics(self.vbcp.mode_names[mode], params=mode_params)
            
            if self.options.VERBOSE:
                print(f"\nDumping statistics for {self.vbcp.mode_names[mode]}:\n")
                print(vbc_stats)

    # Process a single mp4/webm video or use camera index if provided (or no file path is provided, default = 0)
    def process_video(self, file_name):
        self.current_file = str(file_name)
        self.vbcp.run_vbc(file_name)
        
    # Process directory of individual mp4/webm files
    def process_directory(self, directory_path):
        for file_path in sorted(directory_path.iterdir()):
            if file_path.suffix in {'.mp4', '.webm'}:
                self.process_video(file_path)

# Set parser option flags
def set_option(parser: argparse.ArgumentParser, name: str, default: bool, help_text: str):
    arg_name = name.replace("_", "-")
    dest = name 
    if hasattr(argparse, "BooleanOptionalAction"):
        parser.add_argument(
            f"--{arg_name}",
            action=argparse.BooleanOptionalAction,
            dest=dest,
            default=default,
            help=f"{help_text} (default: {default})"
        )
    else:
        # fallback for older Pythons: explicit pair with same dest
        parser.add_argument(f"--{arg_name}", action="store_true", dest=dest, help=help_text)
        parser.add_argument(f"--no-{arg_name}", action="store_false", dest=dest, help=f"Disable {help_text.lower()}")
        parser.set_defaults(**{dest: default})

# Parse command line options and file path, if available
def parse_cli(argv=None) -> Tuple[Optional[str], Options, Optional[str]]:
    parser = argparse.ArgumentParser(
        prog="driver.py",
        description="Process an optional input (file or folder) with option flags (or default from config.py)"
    )

    # Optional, fallback is to use camera index 0
    parser.add_argument(
        "input_path",
        nargs="?",
        metavar="INPUT",
        help="Optional path to input file or folder (if omitted, none will be used)",
        type=str,
        default="0"
    )

    # Explicit --input/-i option 
    parser.add_argument("--input", "-i", dest="input_flag", help="Alternative way to pass input path", default=None)

    # Flags, use config.py defaults
    bool_args = [
        ("mbc", Options.MBC, "Run MBC"),
        ("lbc", Options.LBC, "Run LBC"),
        ("display", Options.DISPLAY, "Show GUI"),
        ("draw", Options.DRAW, "Enable drawing on GUI"),
        ("write", Options.WRITE, "Write output statistics to file"),
        ("debug", Options.DEBUG, "Debug mode (step frame-by-frame)"),
        ("verbose", Options.VERBOSE, "Additional debugging output"),
        ("record", Options.RECORD, "Record output video"),
    ]
    for name, default, help_text in bool_args:
        set_option(parser, name, default, help_text)

    args = parser.parse_args(argv)

    # Decide which input to use: explicit flag overrides positional if both given
    input_path = args.input_flag if args.input_flag is not None else args.input_path

    # Validate only if input_path is provided
    if not input_path.isdigit() and not os.path.exists(input_path):
        parser.error(f"input path does not exist: {input_path}")

    # Map parsed args to Options
    kwargs = {name.upper(): getattr(args, name) for name, _, _ in bool_args}
    options = Options(**kwargs)

    return input_path, options

def main():
    driver = Driver()
    driver.run()
    exit(0)

if __name__ == "__main__":
    main()