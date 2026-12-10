# Snake Maze

## Run locally

Install Python 3, then download or clone this repository. Open a terminal in the project directory and create a virtual environment:

```sh
python3 -m venv .venv
source .venv/bin/activate
```

On Windows, use `py -m venv .venv`, then activate it with `.venv\Scripts\activate` in Command Prompt or `.venv\Scripts\Activate.ps1` in PowerShell.

Install the dependencies and start the simulator:

```sh
python -m pip install -r requirements.txt
python maze_gui.py --port 3001
```

Open [http://127.0.0.1:3001](http://127.0.0.1:3001) in your browser. Press Ctrl+C in the terminal to stop the server.

For instructions on using the simulator, see [Documentation.pdf](Documentation.pdf), which describes the earlier V5A version. For the Level III navigation changes and implementation details, see [Level III notes](LEVEL3_NOTES.md).
