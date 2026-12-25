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

  // 서버가 보낸 오류 한 줄이 열린 메뉴에 가리지 않게 닫는다.
  document.addEventListener("htmx:afterSwap", function (event) {
    var target = event.detail && event.detail.target;
    if (target && target.id === "report-flash") closeMenus(null);
  });

  function fail(event) {
    var elt = event.detail && event.detail.elt;
    if (!elt || !elt.closest || !elt.closest("#tech-page")) return;
    if (!elt.closest(".more-menu, [data-report-undo]")) return;
    var flash = document.getElementById("report-flash");
    if (!flash) return;
    var line = document.createElement("p");
    line.className = "report-flash__line report-flash__line--error";
    line.setAttribute("role", "alert");
    line.textContent = FAILURE;
    flash.textContent = "";
    flash.appendChild(line);
    closeMenus(null);
  }
  document.addEventListener("htmx:responseError", fail);
  document.addEventListener("htmx:sendError", fail);
})();
