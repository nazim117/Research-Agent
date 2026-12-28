# Lab inventory

| Host name | Asset tag | Board | Memory | Storage | Used for |
|---|---|---|---|---|---|
| bench-pi4-01 | MS-0413 | Raspberry Pi 4 | 4 GB | USB SSD, 500 GB | nightly benchmarks |
| soak-pi5-01 | MS-0431 | Raspberry Pi 5 | 8 GB | NVMe, 1 TB | 72-hour soak tests |
| soak-pi5-02 | MS-0341 | Raspberry Pi 5 | 8 GB | SD card, 256 GB | power-cut tests |
| lowmem-01 | MS-0314 | custom board | 512 MB | eMMC, 32 GB | low-memory tests |
| ci-arm-01 | MS-0143 | Rock 5B | 16 GB | NVMe, 1 TB | CI builds |

Ask Tomasz before you unplug a machine. The soak tests cannot be resumed, so a
restart costs up to three days.
