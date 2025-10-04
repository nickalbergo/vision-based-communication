# [Vision-Based Communication as a Formalized Language for Robotics: A Model-Free Approach Using Dense Optical Flow and Contour Analysis](https://repository.lib.ncsu.edu/items/9e9fd1cf-d14b-4799-9a1a-9308b774d898)


## Motivation
Modern approaches to vision-based communication (VBC) struggle with flexibility and generality, limiting both communication semantics and scalability. This research proposes a novel VBC paradigm that is framed as a *language* using formal grammar and encoded with generalized, discrete *lexical vision units* (LVU) instead of relying on data-driven models.

## Overview
- Use a graph to organize a pseudo-language consisting of pertinent words and phrases from robotic literature
    - Graph is constructed via open coding; the final result is an augmented transition network (ATN)
- Encode nodes in this structure using a discrete quantity of LVU
    - Use frequency of coded symbols in literature to determine LVU for each node
- Map segments of motion (for motion-based communication, or MBC) and sequences of LED pulses (for light-based communication, or LBC) to these units
    - Decoded using optical flow and contour analysis

<div align="left">
    <img src="./resources/assets/M3_2m_bright-output.gif"  width="700"/>
</div>
<div align="left">
    <img src="./resources/assets/M3_2m_bright_results.PNG" width="700"/>
</div>

## Contributions
- Development of a flexible pseudo-language for collaborative robotics
- Formal grammar for VBC as opposed to holistic messages
- Model-free decoding using optical flow and contour analysis
- Simultaneous hybrid decoding of motion and light (LED) signals and mitigation of their respective interference

## Experimental Setup and Results
- 5 sample messages from the language at 1, 2, 3, 4, and 5 meters under nominal (~200 lx) and dim (~50 lx) lighting conditions
- MBC results
    - 90.8% average decoding accuracy under nominal (95.8% with optimal tuning) and dim (88.2% with optimal tuning) lighting conditions
    - ~60 and ~35 frames per second (FPS) base performance for nominal/dim lighting, respectively, reaching 700-1000 FPS after region of interest (ROI) is built around communicating agent
- MBC + LBC (VBC) results
    - 85.9% overall mean accuracy
    - ~30 FPS base, 400 FPS ROI

## Agent Agnostic Demonstration
Further tuning and evaluation on additional agents (including human operators) is an area of future work. However, the underlying framework is theoretically generalized:

<div align="left">
    <img src="./resources/assets/human_agent_test.gif" width="400"/>
</div>
    
<em>MBC correctly decoding a simple demonstration of 6 -> 6 LVU. Conceptually, an LVU corresponds to the encoding angle, which is set to 15 degrees.</em>

## Installation 
### Environment
- **OS**: Ubuntu 24.04 (should work with 20.04+)
- **Language**: Python 3.12.3 (should work with 3.8.10+)
- **Libraries** (included in requirements.txt): 
    - opencv-python
    - filterpy
    - pyyaml
- **Hardware**
    - Universal Robots UR5e
    - Cree XLamp XM-L2
    - C270 Logitech Camera (640x480 resolution)
    - AMD Ryzen 7 3700X
### Quick Start
```bash
# Clone repo
git clone https://github.com/nickalbergo/vision-based-communication.git
cd vision-based-communication

# Create virtual Python environment inside project directory
python -m venv .venv

# Activate it (Linux/Mac)
source .venv/bin/activate

# Install requirements via pip
pip install -r requirements.txt

# Run
python driver.py [path] [options]
```

The path can either be:
- An entire directory with subdirectories (i.e. ```samples/hybrid_varied_lighting```)
- The subdirectories themselves (```samples/hybrid_varied_lighting/1m_bright```)
- Individual files (```samples/hybrid_varied_lighting/1m_bright/M1_1m_bright.webm```), or 
- A specified camera index (0, 1, 2, etc.)

If no path is provided, the default is camera index 0.

## Options and Configuration
Options are handled using Python's ```argparse``` library using ```--[option]``` or ```--no-[option]```:
- ```mbc```: run motion-based communication
    - Enabled by default
- ```lbc```: run light-based communication
    - Enabled by default
- ```display```: show GUI
    - Enabled by default
- ```draw```: draw on debug frame inside GUI
    - Enabled by default (drawing is disabled if display is)
- ```write```: write statistics out to text file inside ```data/[mode]``` where mode is either ```MBC``` or ```LBC```
    - Disabled by default
- ```debug```: capture a single frame at a time
    - Disabled by default
    - Pressing ```d``` toggles debug mode
    - Any other key press will advance to next frame
- ```verbose```: output additional information to standard output
    - Disabled by default
- ```record```: record .mp4 of input file or camera stream
    - Disabled by default

The ```config.py``` file inside the config directory holds default options and all parameters for VBC.

## ATN and Language Resources
The resources directory contains supplementary encoding tables for the language (each symbol, what they map to, examples, etc.) and the formal grammar. 

<div align="center">
    <img src="./resources/formal_language/final_atn_lvu.PNG" width="1000"/>
</div>
<div align="center">
<em>High-level augmented transition network overview. Numbers in the top-left of each node represent LVU for the corresponding symbol, where applicable.</em>
</div>
