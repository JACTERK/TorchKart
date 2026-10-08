-- Run the actual interface with substitutes for BizHawk and its socket library.
-- joypad intentionally exposes only APIs present in BizHawk 2.11.
local fixture = assert(io.open(arg[2], "rb"))
local states = fixture:read("*a")
fixture:close()
local frame = 0
local read_offset = 0
local commands = {"R"}
local axes = {-80, -60, -40, -20, 0, 20, 40, 60, 80}
for i = 1, #axes do commands[#commands + 1] = "D" end
commands[#commands + 1] = "C"
local next_command = 0
local digital_cleared, analog_cleared = false, false
local addresses = {
    {0x0F69C4, 4}, {0x0F69CC, 4}, {0x0F69C8, 4}, {0x163288, 4},
    {0x164390, 4}, {0x0F69BC, 2}, {0x0F6BC4, 4}, {0x0F6BE4, 4},
    {0x163068, 4}, {0x18CFE4, 4}, {0x0F69A0, 4}, {0x0E9E74, 4},
    {0x0F6A4C, 4}
}
local address_index = 0

console = {clear = function() end, log = function() end}
-- Report each display change on stderr; stdout carries the wire bytes.
client = {invisibleemulation = function(enabled) io.stderr:write("invisible ", tostring(enabled), "\n") end}
-- One fake second per command, so the script re-reads its display file before each one.
os.time = function() return next_command end
local display_file = arg[1]:match("^(.*[/\\])") .. "display_mode.txt"
local display_toggles = os.getenv("TOGGLE_DISPLAY") == "1" and {[4] = "off", [8] = "on"} or {}
savestate = {load = function(path)
    assert(path == os.getenv("SAVESTATE_PATH"))
    assert(digital_cleared and analog_cleared, "Reset must release scripted input")
end}
joypad = {
    set = function(buttons, controller)
        assert(controller == 1 and next(buttons) == nil)
        digital_cleared = true
    end,
    setanalog = function(axes_to_set, controller)
        assert(controller == 1)
        assert(axes_to_set["X Axis"] == "" and axes_to_set["Y Axis"] == "")
        analog_cleared = true
    end,
    get = function(controller)
        assert(controller == 1 and frame > 0)
        return {
            ["X Axis"] = axes[frame],
            A = frame % 3 ~= 0,
            B = frame % 3 == 2,
            R = frame % 2 == 1,
            Z = frame % 2 == 0
        }
    end
}
emu = {frameadvance = function()
    frame = frame + 1
end}
memory = {read_bytes_as_array = function(address, size, domain)
    address_index = address_index + 1
    assert(domain == "RDRAM")
    assert(address == addresses[address_index][1] and size == addresses[address_index][2])
    local bytes = {}
    for i = 1, size do bytes[i] = states:byte(frame * 50 + read_offset + i) end
    read_offset = read_offset + size
    if read_offset == 50 then read_offset = 0; address_index = 0 end
    return bytes
end}
local peer = {
    connect = function() return true end,
    settimeout = function() end,
    receive = function(_, size)
        assert(size == 1)
        next_command = next_command + 1
        if display_toggles[next_command] then
            local file = assert(io.open(display_file, "w"))
            file:write(display_toggles[next_command], "\n")
            file:close()
        end
        return assert(commands[next_command])
    end,
    send = function(_, packet)
        assert(#packet == (frame == 0 and 50 or 54))
        io.write(packet)
        return #packet
    end,
    close = function() end
}
package.preload.socket = function() return {tcp = function() return peer end} end
dofile(arg[1])
assert(frame == #axes)
