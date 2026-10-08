# Mario Kart 64 BizHawk Lua Interface

## Requirements

- [Lua Sockets](https://lunarmodules.github.io/luasocket/) (included in `../Lua`)

## Configuration

At the top of `mk64_interface.lua` is a configuration block. This contains information regarding:

- Host IP
- Port
- Savestate Path (loaded from `.env`)
- Memory Domain

The host IP is localhost when the emulators run on the same system as the control server. Every client connects to the same port, 54321, and the Python server accepts all of them on one listening socket. Python's `--port` therefore has to stay 54321 unless `PORT` is changed here too. `replay_race.py` always listens on 54321 (`PORT` in `src/replay.py`), so change it there as well.

Set `SAVESTATE_PATH` in `.env` beside `mk64_interface.lua` to the absolute Windows
path of the savestate you create in the `README.md` setup instructions:

```dotenv
SAVESTATE_PATH="C:/path/to/TorchKart/mk64_start.state"
```

The script reads `.env` from its own directory, regardless of BizHawk's working
directory. An existing `SAVESTATE_PATH` process environment variable takes
precedence. A missing or empty setting produces an error at startup. Restart the
Lua script after changing `.env`.

The memory domain (used by BizHawk to read memory from the emulator) for N64 emulation is `RDRAM`.

The display is controlled by `display_mode.txt` beside the script. Its first word is `on` or `off`, and a missing file means `on`. The script checks the file at startup and then at most once a second, before handling a command. When the state changes, it calls `client.invisibleemulation`, which stops or resumes drawing frames and playing sound. Emulation runs faster with the display off. The first check always applies the state, because invisible emulation stays on in BizHawk after a script restarts. `EmulatorManager` writes the file once per run (`off` with `--no-display`), and `toggle_display.py` changes it during a run. The script keeps BizHawk's library as `bizhawk_client`, because its socket variable, `client`, hides the library in the main loop.

## Architecture

### `MEMORY_MAP`

This is a dictionary of key-value pairs, where the key is the memory address to read, and the value is the number of bytes to read from each memory address.

Each dictionary entry is labeled with the name and data type.

The current memory map reads 50 bytes across 13 addresses:

| Address      | Bytes | Name                  | Type              | Description                                             |
|--------------|-------|---------------------- |-------------------|---------------------------------------------------------|
| `0x0F69C4`   | 4     | x velocity            | float             | Kart's X-axis velocity                                  |
| `0x0F69CC`   | 4     | y velocity            | float             | Kart's Y-axis velocity                                  |
| `0x0F69C8`   | 4     | z velocity            | float             | Kart's Z-axis velocity                                  |
| `0x163288`   | 4     | path progress         | signed int        | Path points traversed, cumulative across laps (~1,890 over three laps of Luigi Raceway) |
| `0x164390`   | 4     | lap                   | signed int        | Current lap (-1 = behind start line, 3 = finished)      |
| `0x0F69BC`   | 2     | orientation           | unsigned short    | Heading angle (0 to 65535)                              |
| `0x0F6BC4`   | 4     | wall_1                | fixed-point 16.16 | Wall proximity sensor 1                                 |
| `0x0F6BE4`   | 4     | wall_2                | fixed-point 16.16 | Wall proximity sensor 2                                 |
| `0x163068`   | 4     | track center distance | float             | Distance from track center (-1 to 1 is on-road)         |
| `0x18CFE4`   | 4     | speed                 | float             | Current speed                                           |
| `0x0F69A0`   | 4     | mushroom count        | fixed-point 16.16 | Mushroom count (14=3, 13=2, 12=1, 0=0)                  |
| `0x0E9E74`   | 4     | drift state           | unsigned int      | 0=not drifting, 2=drifting on road, 4=drifting off-road |
| `0x0F6A4C`   | 4     | player effects        | unsigned bitfield | Mini-turbo `0x100`, mushroom boost `0x2000`; flags can coexist |

Python keeps the name `mushroom_boost_raw` for the player-effects field so that
checkpoints and demos stay compatible. The mushroom-boost observation still matches
the exact value `8192`. The `drift_boosts` metric counts rising edges of the
mini-turbo bit `0x100`. The reward does not use this field.


### `STEERING_VALUES`

A lookup table mapping steering indices to analog stick X-axis values:

| Index | Value | Direction    |
|-------|-------|--------------|
| 0     | -80   | Hard Left    |
| 1     | -40   | Slight Left  |
| 2     | 0     | Center       |
| 3     | 40    | Slight Right |
| 4     | 80    | Hard Right   |


### `execute_multi_action`

This function defines the multi-discrete action space. It receives four separate action parameters and maps them to BizHawk controller inputs:

| Parameter  | Values                        | Mapping                            |
|------------|-------------------------------|------------------------------------|
| `throttle` | 0=nothing, 1=forward, 2=brake | A button, B button, Y-axis         |
| `steering` | 0-4 (hard left to hard right) | X-axis via `STEERING_VALUES` table |
| `drift`    | 0=no drift, 1=drift           | R button                           |
| `item`     | 0=no item, 1=use item         | Z button                           |

The function starts by resetting all digital and analog controls to their defaults:

```lua
local digital_controls = {
    A = false,
    B = false,
    R = false,
    Z = false
}

local analog_controls = {
    ["X Axis"] = 0.0,
    ["Y Axis"] = 0.0
}
```

Then applies the appropriate inputs based on the four action parameters. At the end, it calls `joypad.set()` and `joypad.setanalog()` with the control dictionaries, targeting controller port 1.

The corresponding Python-side action space is defined in `environment.py` as:

```python
ACTION_DIMS = [3, 5, 2, 2]  # [throttle, steering, drift, item]
```


### `get_state_bytes`

A helper function that collects the state values from memory (via `MEMORY_MAP`) and returns them as a single byte string.


### Initialization

When started, the script will wait for a connection to the control server, retrying every 2 seconds.


### Connected

Once connected, the client waits for the server to send a command. These commands can be one of the following:

- `R`: Reset the client to the savestate
- `S`: Step the emulator forward with a given action, and send back the state to the control server
- `D`: Demo mode — advance one frame with human input, then send back the state plus the observed action (used for imitation learning recording)
- `C`: Close the connection with the control server

For the `S` command, the client receives 5 bytes: 1 byte for `frame_skip` followed by 4 bytes for the multi-discrete action (`throttle`, `steering`, `drift`, `item`). The action is executed for `frame_skip` consecutive frames before reading and returning the state.

Frame skip is used to speed up training time by repeating the same action for `n` number of frames, combining the feature data over those frames, and returning them to the server. 

For the `D` command, the script reads the human's joypad input after frame advance,
maps it back to the multi-discrete action encoding, and sends 54 bytes total
(50 resulting-state bytes + 4 action bytes). `joypad.get(1)` includes the analog
`X Axis` value as well as digital buttons; BizHawk has no `joypad.getanalog` API.
The recorder pairs that action with the preceding state (the reset response for
the first sample). It reads each complete packet across as many TCP reads as
necessary. `R` releases scripted digital inputs and analog holds before loading
the savestate so human control can resume after a training session.

`replay_race.py` replays a logged race with the same commands: `R`, then the race's
recorded `S` commands with their original frame skip, then `C`. Because every `S`
sets the A, B, R and Z buttons and both stick axes on every frame, these commands
reproduce the race's inputs exactly.

The emulators will freeze until the control server successfully sends a command to each emulator. Under normal operation, they all wait for a successful step, and send the `emu.frameadvance()` command to the emulator to advance the game one frame.
