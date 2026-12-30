"""Native status reports with matching offline English and Japanese narration."""

from datetime import datetime
import re

from amane.agent.formatters import format_tool_result
from amane.reply import BilingualReply

_WEATHER = re.compile(
    r"(?:what(?:'s| is) (?:the )?|show (?:me )?(?:the )?)?(?:current )?"
    r"weather (?:in|for) ([\w ,.\-]{1,90})",
    re.IGNORECASE,
)
_SYSTEM = re.compile(r"(?:(?:tell|show)(?: me)? )?(?:my |the )?system (?:status|specifications|information)",
                     re.IGNORECASE)
_CITIES = {"bengaluru": "ベンガルール", "bangalore": "ベンガルール", "hyderabad": "ハイデラバード",
           "tokyo": "東京"}
_CONDITIONS = {"clear": "晴れ", "sunny": "晴れ", "mainly clear": "おおむね晴れ", "partly cloudy": "一部曇り",
               "cloudy": "曇り", "overcast": "曇り", "mist": "もや", "fog": "霧",
               "light rain": "小雨", "rain": "雨", "heavy rain": "大雨", "rain showers": "にわか雨",
               "thunderstorm": "雷雨"}


def _number(value):
    text = str(value).strip()
    return text if re.fullmatch(r"-?\d+(?:\.\d+)?", text) else None


def weather_report(registry, location):
    tool = registry.get("get_weather")
    if tool is None:
        return None
    data = tool.execute({"location": location})
    display = format_tool_result("get_weather", data)[0]
    place = str(data.get("location") or location).split(",")[0]
    city = _CITIES.get(place.casefold(), place)
    english = [f"Current weather in {place}."]
    japanese = [f"{city}の現在の天気です。"]
    condition = str(data.get("condition") or "")
    if translated := _CONDITIONS.get(condition.casefold()):
        english.append(f"{condition}.")
        japanese.append(f"{translated}です。")
    for key, english_name, english_unit, japanese_name, japanese_unit in (
        ("temperature_c", "Temperature", "degrees Celsius", "気温", "度"),
        ("humidity_percent", "Humidity", "percent", "湿度", "パーセント"),
        ("wind_speed_kmh", "Wind speed", "kilometres per hour", "風速", "キロメートル毎時"),
    ):
        if value := _number(data.get(key)):
            english.append(f"{english_name}: {value} {english_unit}.")
            japanese.append(f"{japanese_name}は{value}{japanese_unit}です。")
    forecast = data.get("forecast") or {}
    high = _number(forecast.get("max_temp_c"))
    low = _number(forecast.get("min_temp_c"))
    if high is not None and low is not None:
        english.append(f"Today's high is {high}, and the low is {low} degrees Celsius.")
        japanese.append(f"今日の最高気温は{high}度、最低気温は{low}度です。")
    return BilingualReply(display, " ".join(english), "".join(japanese))


def system_report(registry):
    reports = []
    values = {}
    for name in ("get_system_time", "get_battery_status", "get_system_info", "get_disk_info", "get_network_status"):
        if (tool := registry.get(name)) is None:
            continue
        try:
            result = tool.execute({})
        except (OSError, RuntimeError, ValueError):
            reports.append(f"{name.replace('_', ' ').capitalize()}: unavailable.")
        else:
            values[name] = result
            reports.append(format_tool_result(name, result)[0])
    if not reports:
        return None
    now = datetime.now().astimezone()
    en = [f"Your local time is {now:%H:%M}."]
    ja = [f"現在の現地時刻は{now.hour}時{now.minute}分です。"]
    battery = values.get("get_battery_status", {})
    if percent := _number(battery.get("battery_percent")):
        en.append(f"Battery charge is {percent} percent.")
        ja.append(f"バッテリー残量は{percent}パーセントです。")
    elif battery.get("has_battery") is False:
        en.append("The operating system did not detect a battery.")
        ja.append("オペレーティングシステムはバッテリーを検出していません。")
    system = values.get("get_system_info", {})
    for key, label, translated in (("cpu_percent", "CPU", "CPU"), ("ram_percent", "Memory", "メモリー")):
        if value := _number(system.get(key)):
            en.append(f"{label} usage is {value} percent.")
            ja.append(f"{translated}使用率は{value}パーセントです。")
    disks = values.get("get_disk_info", [])
    if disks and (free := _number(disks[0].get("free_gb"))):
        en.append(f"The first volume has {free} gigabytes free.")
        ja.append(f"最初のドライブの空き容量は{free}ギガバイトです。")
    return BilingualReply("\n\n".join(reports), " ".join(en), "".join(ja))


def status_command(prompt: str) -> tuple[str, str] | None:
    """Identify standalone read-only status requests without starting tool work."""
    clean = prompt.strip().rstrip("?!.")

    if clean.lower() == "/system" or _SYSTEM.fullmatch(clean):
        return "/system", ""
    if clean.lower().startswith("/weather "):
        return "/weather", clean.partition(" ")[2]
    if (match := _WEATHER.fullmatch(clean)) is not None:
        # Leave compound tasks to the planner.
        if not re.search(r"\b(?:and|then|also)\b", match[1], re.IGNORECASE):
            return "/weather", match[1]
    return None


def named_status_request(prompt, registry):
    """Handle narrow, standalone status questions without calling the model."""
    route = status_command(prompt)
    if route is None:
        return None
    command, argument = route
    return system_report(registry) if command == "/system" else weather_report(registry, argument)
