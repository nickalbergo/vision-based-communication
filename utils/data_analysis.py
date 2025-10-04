# Nick Albergo
# Responsible for analyzing and packaging data from VBC
from pathlib import Path
from itertools import zip_longest
from dataclasses import dataclass, field
from typing import List
from warnings import warn

from config.config import VBCParamsBase
from config.config import lbc_params
from utils.colors import change_color, clear_color, COLOR_MAP

# Clean print of decoded final message
def print_decoded(msg: list):
    if len(msg) == 0:
        print("No symbols found.")
    elif len(msg) == 1:
        print(msg[0])
    else:
        for s in msg[:-1]:
            print(f"{s} -> ", end="")
        print(msg[-1])

# Dataclass to hold VBC statistics for entire run
@dataclass
class VBCStats:
	messages: List = field(default_factory=list)  
	base_fps: float = 0.0
	roi_fps: float = 0.0
	tests: int = 0
	params: VBCParamsBase = None 

	# For test messages only
	correct: int = 0
	expected: int = 0
	accuracy: float = 0.0

# Collects/packages VBC data and writes to file if WRITE option enabled
class DataAnalyzer():
    def __init__(self, modes: list, write: bool, out_dir: str):
        self._modes = modes
        self._write = write
        self._out_dir = out_dir

        # Dictionaries are used for each VBC mode
        self._messages = {}
        self._base_fps_sum = {}
        self._roi_fps_sum = {}
        self._tests = {}                # Number of tests
        # Used for test messages
        self._correct_shifts = {}       # Number of correct vs. number of expected shifts
        self._expected_shifts = {}
        self._init_stat_dictionaries()
        self._expected = None           # Test message dictionary to compare against final encoded messages

    def _init_stat_dictionaries(self):
        for mode_name in self._modes:
            self._messages[mode_name] = []
            self._base_fps_sum[mode_name] = 0
            self._roi_fps_sum[mode_name] = 0
            self._tests[mode_name] = 0
            self._correct_shifts[mode_name] = 0
            self._expected_shifts[mode_name] = 0

    def _update(self, mode_name: str, base_fps: float, roi_fps: float, actual: list, test_name: str=None, condition: str=None):
        # Skip TC signal for LED (MBC handles this dynamically by checking if it is pointing towards the origin)
        if mode_name == "LBC" and (len(actual) >= len(lbc_params.TC)):
            actual = actual[:-(len(lbc_params.TC))]
        # If using test messages, get accuracy
        if test_name:
            expected = list(self._expected[test_name]) 
            matches = sum(1 for e, a in zip_longest(expected, actual, fillvalue=None) if e == a)
            self._correct_shifts[mode_name] += matches
            self._expected_shifts[mode_name] += len(expected)

        self._messages[mode_name].append(actual)
        self._base_fps_sum[mode_name] += base_fps
        self._roi_fps_sum[mode_name] += roi_fps
        self._tests[mode_name] += 1

        # Append individual results to text file inside data/[mode]/
        if self._write:
            out = Path(f"{self._out_dir}/{mode_name}/individual_statistics.txt")
            out.parent.mkdir(parents=True, exist_ok=True)

            with open(out, 'a') as f:
                if test_name:
                    # Include lighting condition if available
                    c = condition if condition else ""
                    f.write(f"{mode_name} test message {test_name} ({c})\n")
                else:
                    f.write(f"{mode_name} encoded message")
                f.write(f"\tFPS (base / ROI): {base_fps} / {roi_fps}\n")
                f.write(f"\tLVU sequence: {actual}\n")    

                # Append accuracy results to the end
                if test_name:
                    f.write(f"\tExpected: {expected}\n")
                    f.write(f"\tAccuracy: {matches} / {len(expected)}\n")

                f.write("\n")

    def load_expected(self, data: dict):
        self._expected = data

    # Attempt to match file name with test message names from _expected dictionary
    def _get_test_name_from_file(self, file_path: str) -> str | None:
        for key in self._expected:
            if key in file_path:
                return key
        return None

    # Attempt to get environmental conditions from file path
    def _get_condition_from_file(self, file_path: str) -> str | None:
        if "bright" in file_path:
            return "nominal lighting"
        elif "dim" in file_path:
            return "dim lighting"
        else:
            return None

    # Update running data
    # file_path can be an int (in the case of camera index) or string
    def analyze(self, file_path, mode_name: str, message: list, base_fps: float, roi_fps: float):
        # Analyze test data for accuracy
        if self._expected:
            test_name = self._get_test_name_from_file(file_path)
            condition = self._get_condition_from_file(file_path)
            if test_name != None:
                self._update(mode_name, base_fps, roi_fps, list(message), test_name=test_name, condition=condition)
                return
            else:
                warn(f"""Expected results not found matching file {file_path}, unable to retrieve accuracy.
                                Ensure file name includes respective target message from sample_messages.py mapping 
                                and is loaded from driver via load_expected(mapping_name)          
                                """)
        # Can only get FPS statistics if not using test data (or if test data cannot be retrived)
        self._update(mode_name, base_fps, roi_fps, list(message))

    # Print current statistics for selected mode
    def print_statistics(self, mode_name: str, color: str, decoded: list):
        if mode_name in self._modes:
            # Divide by 0 check + checks for if we have added relevant data
            ntests = self._tests[mode_name]

            if ntests > 0:
                print(f"{color}{mode_name}{COLOR_MAP["reset"]} message data:")
                change_color("cyan")
                print(f"\tEncoding: {self._messages[mode_name][-1]}")
                avg_bfps = self._base_fps_sum[mode_name] / ntests
                avg_rfps = self._roi_fps_sum[mode_name] / ntests
                change_color("orange")
                print(f"\tFPS (base / ROI): {round(avg_bfps,2)} / {round(avg_rfps,2)}")
                if self._expected:
                    clear_color()
                    acc = self._correct_shifts[mode_name] / self._expected_shifts[mode_name]
                    acc_color = "green" if acc > .75 else "yellow" if acc > .50 else "red"
                    plural = "" if ntests == 1 else "s"
                    print(f"{color}{mode_name}{COLOR_MAP["reset"]} accuracy across {ntests} test{plural}:")
                    change_color(acc_color)
                    print(f"\t{round(acc,2)} ({self._correct_shifts[mode_name]} of {self._expected_shifts[mode_name]} symbols)")
                print(f"{color}{mode_name}{COLOR_MAP["reset"]} decoded message:{color}")
                # Skip TC signal for LBC
                if mode_name == "LBC":
                    decoded = decoded[:-(len(lbc_params.TC))]
                print_decoded(decoded)
                clear_color()
                print()

    # Computes/packages overall results and writes them to file, optionally can include parameters for the mode
    def package_statistics(self, mode_name: str, params=None) -> VBCStats:
        stats = VBCStats()

        if mode_name in self._tests:
            if self._tests[mode_name] > 0:
                stats.messages = self._messages[mode_name]
                stats.base_fps = self._base_fps_sum[mode_name] / self._tests[mode_name]
                stats.roi_fps = self._roi_fps_sum[mode_name] / self._tests[mode_name]
                stats.tests = self._tests[mode_name]
                stats.params = params

                if self._expected:
                    stats.correct = self._correct_shifts[mode_name]
                    stats.expected = self._expected_shifts[mode_name]
                    stats.accuracy = self._correct_shifts[mode_name] / self._expected_shifts[mode_name]

            # Append final combined results to text file inside data/[mode]/
            if self._write:
                out = Path(f"{self._out_dir}/{mode_name}/combined_statistics.txt")
                out.parent.mkdir(parents=True, exist_ok=True)

                with open(out, 'a') as f:
                    f.write(f"{mode_name} total stats\n")
                    f.write(f"\tFPS (base / ROI): {stats.base_fps} / {stats.roi_fps}\n")
                    f.write(f"\tParameters: {stats.params}\n")
                    f.write(f"\tNumber of messages: {stats.tests}\n")
                    for m in stats.messages:
                        f.write(f"\t\t{m}\n")
                    if self._expected:
                        f.write(f"\tAccuracy: {round(stats.accuracy,2)} ({stats.correct} of {stats.expected} symbols)\n")
                    f.write("\n")
        return stats