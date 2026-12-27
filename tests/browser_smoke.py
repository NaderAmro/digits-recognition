"""Optional end-to-end checks. Pass the URL of a running DigitLab app."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:7860"


def snapshot(page, name):
    if folder := os.environ.get("DIGITLAB_SCREENSHOTS"):
        page.screenshot(path=Path(folder) / (name + ".png"), full_page=True)


def drag(page, points):
    box = page.locator("#ink").bounding_box()
    assert abs(box["width"] - box["height"]) <= 1
    for i, (x, y) in enumerate(points):
        page.mouse.move(box["x"] + x * box["width"], box["y"] + y * box["height"],
                        steps=12 if i else 1)
        if not i:
            page.mouse.down()
    page.mouse.up()
    page.mouse.move(5, 5)


def call(page, selector):
    with page.expect_response(lambda response: "/component_server" in response.url) as event:
        page.locator(selector).click()
    assert event.value.status == 200
    response = event.value.json()
    expect(page.locator("#guess")).to_be_enabled()
    return response


def check_reset(page):
    expect(page.locator("#digit")).to_have_text("?")
    expect(page.locator("#percent")).to_have_text("—")
    expect(page.locator("#truth")).to_be_hidden()
    expect(page.locator("#preview img")).to_be_hidden()
    expect(page.locator("#scores .winner")).to_have_count(0)
    expect(page.locator("#maps img")).to_have_count(0)
    assert page.locator("#scores output").all_inner_texts() == ["—"] * 10


def desktop(browser):
    page = browser.new_page(viewport={"width": 1366, "height": 875})
    page.set_default_timeout(9000)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(URL)
    get = page.locator
    expect(get("#guess")).to_be_visible()
    assert get(".board").bounding_box()["x"] < get(".prediction").bounding_box()["x"]
    check_reset(page)
    call(page, "#guess")
    expect(get("#notice")).to_contain_text("draw a digit")
    print("Blank board prompt passed")
    get("#size").press("ArrowRight")
    expect(get("#size-value")).to_have_text("29 px")
    drag(page, [(0.24, 0.23), (0.52, 0.22), (0.74, 0.20), (0.58, 0.48), (0.44, 0.78)])
    assert not get("#notice").is_visible()
    original = get("#ink").evaluate("c => c.toDataURL()")
    first = call(page, "#guess")
    print("Drawn digit", first["digit"], "confidence", first["confidence"])
    expect(get("#digit")).to_have_text("7")
    expect(get("#scores .winner b")).to_have_text("7")
    expect(get("#percent")).to_have_text(f"{first['confidence']:.2f}%")
    assert get("#scores output").all_inner_texts() == [f"{s * 100:.2f}%" for s in first["scores"]]
    assert get("#preview img").get_attribute("src") == first["preview"]
    assert get("#preview img").evaluate("i => i.naturalWidth") == 28
    get("#features summary").click()
    expect(get("#maps img")).to_have_count(8)
    expect(get("#maps h4")).to_have_text(["conv1", "conv2"])
    snapshot(page, "prediction")
    expect(get("#hint")).to_be_hidden()
    assert call(page, "#guess") == first
    page.evaluate("window.scrollTo(0,0)")
    drag(page, [(0.32, 0.5), (0.70, 0.49)])
    check_reset(page)
    assert get("#ink").evaluate("c => c.toDataURL()") != original
    call(page, "#guess")
    get("#undo").click()
    check_reset(page)
    assert get("#ink").evaluate("c => c.toDataURL()") == original
    assert call(page, "#guess") == first
    # Start inference and clear the board in the same browser task. A late
    # network response must not restore the old result or activation images.
    with page.expect_response(lambda r: "/component_server" in r.url) as pending:
        page.evaluate("""() => {
            document.querySelector('#guess').click();
            document.querySelector('#clear').click();
        }""")
    assert pending.value.json() == first
    page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
    check_reset(page)
    expect(get("#hint")).to_be_visible()
    expect(get("#undo")).to_be_disabled()
    assert "message" in call(page, "#guess")
    print("Mouse drawing, brush size, maps, repeated guesses, Undo and Clear passed")
    sample = call(page, "#random")
    assert set(sample) == {"index", "display"}
    check_reset(page)
    expect(get("#sample-tag")).to_be_visible()
    result = call(page, "#guess")
    expect(get("#truth")).to_contain_text(str(result["label"]))
    assert result == call(page, "#guess")
    print("Held-out index", sample["index"], "label", result["label"], "scores", result["scores"])
    snapshot(page, "sample")
    drag(page, [(0.4, 0.4), (0.5, 0.5)])
    check_reset(page)
    assert call(page, "#guess")["label"] is None
    get("#undo").click()
    check_reset(page)
    assert call(page, "#guess") == result
    assert call(page, "#random")["index"] != sample["index"]
    check_reset(page)
    get("#clear").click()
    assert "message" in call(page, "#guess")
    get("#tab-stats").click()
    expect(get(".matrix td")).to_have_count(100)
    expect(get(".classes tbody tr")).to_have_count(10)
    expect(get(".metrics")).to_contain_text("99.17%")
    assert get(".history img").evaluate("i => i.naturalWidth > 0")
    snapshot(page, "performance")
    get("#tab-draw").click()
    for width in (1280, 980, 820, 768, 390, 320):
        page.set_viewport_size({"width": width, "height": 768})
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        if width == 1280:
            snapshot(page, "laptop")
    assert not errors, errors
    print("Test digit, label reveal, sample edits and saved performance passed")
    page.close()


def mobile(browser):
    page = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
    page.goto(URL)
    board = page.locator("#ink")
    expect(board).to_be_visible()
    box = board.bounding_box()
    assert page.locator(".prediction").bounding_box()["y"] > box["y"] + box["height"]
    client = page.context.new_cdp_session(page)
    for i in range(21):
        point = {"x": box["x"] + box["width"] / 2, "y": box["y"] + (0.14 + i * 0.035) * box["height"]}
        client.send("Input.dispatchTouchEvent", {
            "type": "touchStart" if not i else "touchMove", "touchPoints": [point],
        })
    client.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    expect(page.locator("#undo")).to_be_enabled()
    # Separate the simulated swipe and tap. Chrome may swallow a tap sent
    # in the same gesture sequence immediately after a fast touch drag.
    page.wait_for_timeout(400)
    page.locator("#guess").tap()
    expect(page.locator("#digit")).to_have_text("1")
    snapshot(page, "touch")
    page.locator("#undo").tap()
    check_reset(page)
    expect(page.locator("#hint")).to_be_visible()
    print("Mobile layout, touch drawing and Undo passed")
    page.close()


if __name__ == "__main__":
    with sync_playwright() as pw:
        chrome = pw.chromium.launch(channel=os.environ.get("DIGITLAB_BROWSER", "chrome"))
        try:
            desktop(chrome)
            mobile(chrome)
        finally:
            chrome.close()
