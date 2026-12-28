// 신고 더보기 메뉴 (ARG-346): 바깥 클릭·Escape로 닫고, 요청이 서버에 닿지 못했거나
// 5xx·403으로 끝나면(htmx는 본문을 끼우지 않는다) 화면은 둔 채 오류 한 줄만 띄운다.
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
})();
