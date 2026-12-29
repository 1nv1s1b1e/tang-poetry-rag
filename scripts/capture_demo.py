"""Capture a real local demonstration. The raw recording includes waiting time."""
import argparse
import json
from pathlib import Path
import re
import time

from playwright.sync_api import sync_playwright


def capture(url, output, record):
    output.mkdir(parents=True, exist_ok=False)
    events, errors, responses = [], [], []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        viewport = dict(width=1440, height=900)
        options = dict(viewport=viewport, device_scale_factor=1, locale='zh-CN', reduced_motion='reduce')
        if record:
            options.update(record_video_dir=output, record_video_size=viewport)
        context = browser.new_context(**options)
        page = context.new_page()
        page.set_default_timeout(260000)
        page.on('pageerror', lambda error: errors.append(str(error)))
        start = time.monotonic()

        def stage(key, label):
            events.append(dict(key=key, label=label, time=round(time.monotonic() - start, 3)))
            print(events[-1], flush=True)

        def rest(seconds):
            if record:
                page.wait_for_timeout(round(1000 * seconds))

        def focus(control):
            control.scroll_into_view_if_needed()
            control.hover()
            rest(.33)

        def click(control):
            focus(control)
            control.click()

        def submit(control):
            focus(control)
            with page.expect_response(lambda item: item.url.endswith('/api/chat')) as response:
                control.click()
            reply = response.value
            if not reply.ok:
                raise RuntimeError(f'HTTP {reply.status}')
            page.wait_for_function("()=>!document.querySelector('#send').disabled")
            data = reply.json()
            data.pop('session_id', None)
            responses.append(data)
            page.mouse.move(24, 40)
            page.locator('#question').blur()
            return data

        def reset():
            click(page.locator('#reset'))
            page.evaluate('window.scrollTo(0, 0)')
            page.locator('#question').blur()

        def screenshot(name, full=False):
            page.mouse.move(24, 40)
            page.locator('#question').blur()
            page.screenshot(path=output / (name + '.png'), full_page=full, animations='disabled')

        try:
            page.goto(url, wait_until='networkidle')
            page.wait_for_selector('#model-state[data-ready="yes"]')
            if page.locator('#strategy').input_value() != 'passage':
                raise RuntimeError('Missing passage index')
            send = page.locator('#send')
            choices = page.locator('#examples > button.sample')
            stage('start', '唐诗原文助教  ·  12,000 首原诗，56,236 个原文段落')
            screenshot('home')
            rest(2.7)
            stage('clue', '只记得香烟、蝴蝶和鸳鸯，能不能找回原诗？')
            click(choices.nth(0))
            rest(2.3)
            stage('clue-wait', '从整首和分联索引中查找候选作品')
            result = submit(send)
            if result.get('selected_id') != 'T0f879d57b059':
                raise ValueError('Unexpected first source')
            stage('clue-done', '温庭筠《博山》  ·  三处线索分布在前两联')
            rest(1.7)
            click(page.locator('.refs summary').first)
            rest(.7)
            if page.locator('mark').count() < 2:
                raise ValueError('Expected multiple highlighted passages')
            screenshot('boshan', True)
            rest(4)
            reset()
            stage('claim', '把两句真实的诗拼在一起，试着核对出处')
            click(choices.nth(1))
            rest(2)
            stage('claim-wait', '逐字核对完整诗句')
            result = submit(send)
            if result['status'] != 'refused' or len(result['corrections']) != 2:
                raise ValueError('The two sources were not separated')
            stage('claim-done', '前一句在《江雪》，后一句在《山居秋暝》')
            screenshot('corrections', True)
            rest(4)
            click(page.locator('.correct-one .refs summary').first)
            rest(2.7)
            reset()
            stage('read', '从“明月松间照”接着读，系统会记住当前句序')
            click(choices.nth(2))
            rest(1)
            first = submit(send)
            if first['position']['index'] != 4:
                raise ValueError('Expected fourth line')
            rest(1.9)
            next_line = page.get_by_role('button', name='下一句', exact=True)
            second = submit(next_line)
            if second['position']['index'] != 5:
                raise ValueError('Expected fifth line')
            rest(1.7)
            stage('read-done', '再问下一句，右侧原文同步移到第六句')
            third = submit(next_line)
            if third['position']['index'] != 6:
                raise ValueError('Expected sixth line')
            rest(.5)
            screenshot('read', True)
            rest(3)
            previous = submit(page.get_by_role('button', name='上一句', exact=True))
            if previous['position']['index'] != 5:
                raise ValueError('Previous line was incorrect')
            rest(1.6)
            reset()
            stage('compare', '比较《江雪》和《山居秋暝》的山水意象')
            click(page.locator('#compare-example'))
            rest(2.1)
            stage('compare-wait', '长文中初选两联，再把指定作品单独复核')
            result = submit(send)
            if not result.get('measured_input_over_32768') or not result['generation_validation_passed']:
                raise ValueError('Check the long comparison backend and evidence')
            usage = result['usage']['prompt_tokens']
            stage('compare-done', f'本次选段实际输入 {usage:,} tokens，原文和解读分别显示')
            rest(2.1)
            click(page.locator('details.compact summary').first)
            rest(1.8)
            screenshot('long', True)
            stage('compare-source', '展开出处，按段号核对每首诗的原文')
            click(page.locator('.refs summary').first)
            click(page.locator('.refs summary').last)
            page.locator('.refs').last.scroll_into_view_if_needed()
            rest(.8)
            screenshot('long-expanded', True)
            if page.locator('details mark').count() != 2:
                raise ValueError('Expected two cited passages')
            rest(4.3)
            reset()
            stage('end', '唐诗原文与出处问答系统  ·  课堂演示')
            rest(2.6)
            stage('stop', '')
            if errors:
                raise RuntimeError(errors)
        except Exception:
            screenshot('problem', True)
            raise
        finally:
            context.close()
            browser.close()
            (output / 'timeline.json').write_text(json.dumps(events, ensure_ascii=False, indent=2), encoding='utf8')
            (output / 'responses.json').write_text(json.dumps(responses, ensure_ascii=False, indent=2), encoding='utf8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:7860')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--record', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'http://(?:127\.0\.0\.1|localhost):[0-9]{1,5}/?', args.base_url):
        parser.error('A loopback port is required')
    capture(args.base_url, args.output, args.record)


if __name__ == '__main__':
    main()
