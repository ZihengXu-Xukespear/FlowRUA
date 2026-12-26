"""Interactive role selection for two standard D435 cameras."""

import argparse

from realsense_local import enumerate_devices, is_standard_d435, load_sdk, select_d435
from station import launch, options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local", action="store_true", help="Only process observations locally"
    )
    parser.add_argument(
        "--camera-only", action="store_true", help="Show cameras without speech"
    )
    parser.add_argument("--language", choices=("zh", "en"), default="zh")
    parser.add_argument(
        "--wrist-ir2",
        action="store_true",
        help="Use wrist IR2 instead of the default RGB",
    )
    args = parser.parse_args()
    if args.camera_only and not args.local:
        parser.error("--camera-only requires --local")
    devices = enumerate_devices(load_sdk())
    for device in devices:
        print(
            device.get("name"),
            device.get("serial_number"),
            device.get("usb_type_descriptor", ""),
        )
    d435 = [d for d in devices if is_standard_d435(d)]
    if len(d435) < 2:
        parser.exit(
            1,
            "需要两台标准 D435。\n",
        )
    try:
        global_serial = input("输入底座右侧全局相机序列号  ").strip()
        wrist_serial = input("输入腕部相机序列号  ").strip()
        select_d435(devices, global_serial)
        select_d435(devices, wrist_serial)
        if global_serial == wrist_serial:
            raise ValueError("两个角色必须使用不同相机")
    except (ValueError, EOFError) as exc:
        parser.exit(1, f"相机选择失败。{exc}\n")
    argv = [
        "--global-serial",
        global_serial,
        "--wrist-serial",
        wrist_serial,
        "--language",
        args.language,
    ]
    if args.camera_only:
        argv.append("--camera-only")
    if args.wrist_ir2:
        argv.append("--wrist-ir2")
    if not args.local:
        argv.extend(["--remote", "--connect"])
    launch(options(argv))


if __name__ == "__main__":
    main()
