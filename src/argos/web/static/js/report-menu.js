// 신고 더보기 메뉴 (ARG-346): 바깥 클릭·Escape로 닫고, 요청이 서버에 닿지 못했거나
// 5xx·403으로 끝나면(htmx는 본문을 끼우지 않는다) 화면은 둔 채 오류 한 줄만 띄운다.
// 페이지가 없어지는 신고(ARG-348)는 이전 화면으로 옮겨 가서 그곳의 #app-flash에 확인을 보인다.
(function () {
  "use strict";

  var FAILURE = "반영하지 못했어요. 잠시 뒤 다시 시도해 주세요.";

  function closeMenus(except) {
    var open = document.querySelectorAll(".more-menu[open]");
    for (var i = 0; i < open.length; i++) {
      if (open[i] !== except) open[i].removeAttribute("open");
    }
  }

  document.addEventListener("click", function (event) {
    var target = event.target;
    closeMenus(target && target.closest ? target.closest(".more-menu") : null);
  });

  document.addEventListener("keydown", function (event) {
    if (event.key !== "Escape") return;
    var open = document.querySelector(".more-menu[open]");
    if (!open) return;
    closeMenus(null);
    var toggle = open.querySelector("summary");
    if (toggle) toggle.focus();
  });

  // 목록 아래쪽 버튼을 누르면 위의 한 줄이 화면 밖일 수 있다. 안 보일 때만 옮기고(부드러운
  // 스크롤 없음), 상단 바·하단 탭 바 여백은 CSS scroll-margin이 맡는다.
  function reveal(line) {
    if (line) line.scrollIntoView({ block: "nearest" });
  }

  // 신고 요청을 내는 요소는 모두 data-report-action을 단다 — 새 항목도 그것만 달면 된다.

  // 서버가 보낸 한 줄이 열린 메뉴에 가리지 않게 닫는다. 저장은 됐는데 확인만 온 경우
  // (#report-confirm)에는 앞선 오류를 지운다.
  document.addEventListener("htmx:afterSwap", function (event) {
    var target = event.detail && event.detail.target;
    if (!target) return;
    if (target.id === "report-error") {
      closeMenus(null);
      reveal(document.querySelector("#report-error p"));
    }
    if (target.id === "report-confirm") {
      closeMenus(null);
      var error = document.getElementById("report-error");
      if (error) error.textContent = "";
    }
  });

  // 신고·되돌리기가 화면을 바꾸면 누른 버튼이 사라져 초점이 BODY로 간다 — 확인 줄로 옮긴다.
  document.addEventListener("htmx:afterSettle", function (event) {
    var detail = event.detail;
    var elt = detail && detail.requestConfig && detail.requestConfig.elt;
    if (!elt || !elt.hasAttribute("data-report-action")) return;
    var target = detail.target;
    if (!target || (target.id !== "tech-page" && target.id !== "report-confirm")) return;
    var line = document.querySelector("#report-confirm p");
    if (line) line.focus({ preventScroll: true });
    reveal(line);
  });

  function fail(event) {
    var elt = event.detail && event.detail.elt;
    if (!elt || !elt.closest || !elt.closest("[data-report-action]")) return;
    var slot = document.getElementById("report-error");
    if (!slot) return;
    var line = document.createElement("p");
    line.className = "report-flash__line report-flash__line--error";
    line.setAttribute("role", "alert");
    line.textContent = FAILURE;
    slot.textContent = "";
    slot.appendChild(line);
    closeMenus(null);
    reveal(line);
  }
  document.addEventListener("htmx:responseError", fail);
  document.addEventListener("htmx:sendError", fail);

  // --- 화면을 옮기는 신고 (ARG-348) ----------------------------------------

  var FLASH_KEY = "argos:flash";
  var CHANGED_KEY = "argos:report-changed";
  var loadedAt = Date.now();

  // sessionStorage를 못 쓰는 환경에서는 확인만 안 보이고 나머지는 그대로다.
  function store(key, value) {
    try { sessionStorage.setItem(key, value); } catch (err) {}
  }

  function read(key) {
    try { return sessionStorage.getItem(key); } catch (err) { return null; }
  }

  // 옛 화면에 남은 칩이 다시 보이지 않게: 서비스 워커의 피드·포트폴리오 사본과 htmx의
  // 뒤로 가기 사본을 버리고, 뒤로 가기 캐시에서 살아난 화면은 pageshow에서 새로 읽는다.
  function dropStaleScreens() {
    store(CHANGED_KEY, String(Date.now()));
    try { localStorage.removeItem("htmx-history-cache"); } catch (err) {}
    if (!window.caches) return Promise.resolve();
    var options = { ignoreSearch: true, ignoreVary: true };
    return caches.keys().then(function (names) {
      return Promise.all(names.map(function (name) {
        return caches.open(name).then(function (cache) {
          return Promise.all([cache.delete("/feed", options), cache.delete("/portfolio", options)]);
        });
      }));
    }).catch(function () {});
  }

  window.addEventListener("pageshow", function (event) {
    if (event.persisted && Number(read(CHANGED_KEY)) > loadedAt) location.reload();
  });

  // 같은 출처의 직전 화면. 없거나 지금 페이지 자신이거나 로그인 화면이면 피드.
  function previousScreen() {
    if (document.referrer) {
      var from = new URL(document.referrer);
      if (from.origin === location.origin && from.pathname !== location.pathname
          && from.pathname !== "/login") {
        return from.href;
      }
    }
    return "/feed";
  }

  function flashLine(message, isError) {
    var line = document.createElement("p");
    line.className = "report-flash__line" + (isError ? " report-flash__line--error" : "");
    line.setAttribute("role", isError ? "alert" : "status");
    var text = document.createElement("span");
    text.textContent = message;
    line.appendChild(text);
    return line;
  }

  function appError(message) {
    var slot = document.getElementById("app-flash");
    if (!slot) return;
    var old = slot.querySelector(".report-flash__line--error");
    if (old) old.remove();
    var line = flashLine(message, true);
    slot.appendChild(line);
    reveal(line);
  }

  // 저장해 둔 확인을 한 번 그리고 지운다.
  function showStoredFlash() {
    var slot = document.getElementById("app-flash");
    var raw = read(FLASH_KEY);
    if (!slot || !raw) return;
    try { sessionStorage.removeItem(FLASH_KEY); } catch (err) {}
    var flash;
    try { flash = JSON.parse(raw); } catch (err) { return; }
    var line = flashLine(String(flash.message), false);
    line.tabIndex = -1;
    if (flash.undo_url) {
      var button = document.createElement("button");
      button.type = "button";
      button.className = "report-flash__undo";
      button.textContent = "되돌리기";
      button.addEventListener("click", function () { undo(flash.undo_url, button); });
      line.appendChild(button);
    }
    slot.appendChild(line);
    line.focus({ preventScroll: true });
    reveal(line);
  }

  function show(flash) {
    store(FLASH_KEY, JSON.stringify(flash));
  }

  // CSRF는 다른 신고 요청과 같이 브라우저의 Sec-Fetch-Site/Origin으로 지난다.
  function undo(url, button) {
    button.disabled = true;
    fetch(url, { method: "POST", headers: { "HX-Request": "true" } })
      .then(function (res) {
        var login = res.headers.get("HX-Redirect");
        if (login) { location.assign(login); return; }
        if (!res.ok) throw new Error("undo " + res.status);
        var trigger = res.headers.get("HX-Trigger");
        var done = trigger && JSON.parse(trigger)["report:undone"];
        if (done) {
          show({ message: done.message });
          return dropStaleScreens().then(function () { location.reload(); });
        }
        // 거절·저장 실패: 서버가 보낸 한 줄의 글자만 옮긴다.
        return res.text().then(function (html) {
          var line = new DOMParser().parseFromString(html, "text/html").querySelector("p");
          button.disabled = false;
          appError((line && line.textContent.trim()) || FAILURE);
        });
      })
      .catch(function () {
        button.disabled = false;
        appError(FAILURE);
      });
  }

  // 서버의 HX-Trigger: 지금 페이지가 없어졌다. history.back()은 캐시된 옛 화면을 보인다.
  document.addEventListener("report:leave", function (event) {
    var detail = event.detail || {};
    show({ message: detail.message, undo_url: detail.undo_url });
    var next = previousScreen();
    dropStaleScreens().then(function () { location.replace(next); });
  });

  // 같은 화면에서 새 신고를 시작하면 앞 화면에서 가져온 확인은 치운다.
  document.addEventListener("htmx:beforeRequest", function (event) {
    var elt = event.detail && event.detail.elt;
    var slot = document.getElementById("app-flash");
    if (slot && elt && elt.hasAttribute && elt.hasAttribute("data-report-action")) {
      slot.textContent = "";
    }
  });

  // htmx의 뒤로 가기 사본에서 살아난 "되돌리기"는 눌리지 않는다(리스너가 없다).
  document.addEventListener("htmx:beforeHistorySave", function () {
    var slot = document.getElementById("app-flash");
    if (slot) slot.textContent = "";
  });

  showStoredFlash();
})();
