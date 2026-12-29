"""Trim idle waits from a captured demo, preserving every action and actual model reply."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def timestamp(seconds, srt=False):
    ticks = round(seconds * 100)
    sec, centis = divmod(ticks, 100)
    mins, sec = divmod(sec, 60)
    hours, mins = divmod(mins, 60)
    if srt:
        return f'{hours:02}:{mins:02}:{sec:02},{centis:02}0'
    return f'{hours}:{mins:02}:{sec:02}.{centis:02}'


def edit_plan(events, duration):
    times = {event['key']: event['time'] for event in events}
    if not events or events[0]['key'] != 'start' or events[-1]['key'] != 'stop':
        raise ValueError('A complete demo recording is required')
    if len(times) != len(events) or not all(a['time'] < b['time'] for a, b in zip(events, events[1:])):
        raise ValueError('Invalid event order')
    if abs(duration - times['stop']) > 1.5:
        raise ValueError('Check the recording against the event timeline')
    start, end = max(0, times['start'] - .08), min(duration, times['stop'])
    clips = []
    for key in ('clue', 'claim', 'compare'):
        begin, done = times[f'{key}-wait'], times[f'{key}-done']
        if done - begin > 3.5:
            clips.append((start, begin + 1.65))
            start = done - .75
    clips.append((start, end))
    if any(b <= a for a, b in clips):
        raise ValueError('Invalid cut')
    def edited(t):
        return sum(max(0, min(t, b) - a) for a, b in clips)
    captions = []
    for event, following in zip(events, events[1:]):
        key = event['key']
        if key.endswith('-wait') and following['time'] - event['time'] < 1.45:
            if captions:
                captions[-1][1] = edited(following['time'])
            continue
        captions.append([edited(event['time']) if captions else 0,
                         edited(following['time']), event['label']])
    return clips, captions


def render(folder, output, font):
    video, = folder.glob('*.webm')
    events = json.loads((folder / 'timeline.json').read_text(encoding='utf8'))
    info = subprocess.check_output(['ffprobe', '-v', 'error', '-of', 'json', '-show_entries',
                                    'stream=width,height:format=duration', str(video)], text=True)
    meta = json.loads(info)
    if meta['streams'][0] != {'width': 1440, 'height': 900}:
        raise ValueError('Use the capture_demo viewport')
    clips, captions = edit_plan(events, float(meta['format']['duration']))
    label = '实测录屏  ·  等待已缩短' if len(clips) > 1 else '实测录屏'
    ass = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1440
PlayResY: 984
ScaledBorderAndShadow: yes
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Main,{font},31,&H00F2F8FB,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,4,50,30,0,1
Style: Note,{font},22,&H00B9DAD7,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,6,30,50,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    srt = []
    for number, (a, b, text) in enumerate(captions, 1):
        clean = text.replace('{', '（').replace('}', '）').replace('\\', '').replace('\n', ' ')
        ass += f'Dialogue: 0,{timestamp(a)},{timestamp(b)},Main,,0,0,0,,{{\\pos(48,942)}}{clean}\n'
        srt.append(f'{number}\n{timestamp(a, True)} --> {timestamp(b, True)}\n{clean}\n')
    ass += f'Dialogue: 0,0:00:00.00,{timestamp(captions[-1][1])},Note,,0,0,0,,{{\\pos(1392,942)}}{label}\n'
    filters = [f'[0:v]trim=start={a:.3f}:end={b:.3f},setpts=PTS-STARTPTS[v{i}]'
               for i, (a, b) in enumerate(clips)]
    filters.append(''.join(f'[v{i}]' for i in range(len(clips))) +
                   f'concat=n={len(clips)}:v=1:a=0,fps=25,pad=1440:984:0:0:color=0x183f39,ass=timeline.ass[out]')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        (Path(tmp) / 'timeline.ass').write_text(ass, encoding='utf8')
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-n', '-i', str(video.resolve()),
                        '-filter_complex', ';'.join(filters), '-map', '[out]', '-an', '-pix_fmt', 'yuv420p',
                        '-c:v', 'libx264', '-crf', '17', '-preset', 'medium', '-threads', '5',
                        '-movflags', '+faststart', str(output.resolve())], cwd=tmp, check=True)
    output.with_suffix('.srt').write_text('\n'.join(srt), encoding='utf8', newline='\n')
    print(len(captions), 'captions,', round(captions[-1][1], 2), 'seconds,', output.stat().st_size, 'bytes')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--font', default='Microsoft YaHei')
    args = parser.parse_args()
    if args.output.suffix != '.mp4' or args.output.exists() or args.output.with_suffix('.srt').exists():
        parser.error('Use a new .mp4 and subtitle path')
    if any(ch in args.font for ch in ',\r\n'):
        parser.error('Font must be a family name')
    render(args.folder, args.output, args.font)


if __name__ == '__main__':
    main()
