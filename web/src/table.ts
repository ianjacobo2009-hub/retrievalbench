// Sortable, keyboard-navigable data table with a sticky header.
// Arrow keys move between rows; Enter opens the row when it has an action.
import { h } from "./dom";

export interface Column<T> {
  key: string;
  label: string;
  numeric?: boolean;
  render: (row: T) => Node | string;
  sortValue?: (row: T) => number | string;
}

export interface TableOptions<T> {
  caption: string;
  onOpen?: (row: T) => void;
  // Server-sorted tables pass the current sort and get told about changes.
  sort?: { key: string; descending: boolean };
  onSort?: (key: string, descending: boolean) => void;
}

export function dataTable<T>(columns: Column<T>[], rows: T[], options: TableOptions<T>): HTMLElement {
  let sort = options.sort ?? { key: "", descending: false };
  const tbody = h("tbody");
  const headRow = h("tr");
  const table = h("table", { class: "data" }, h("caption", { class: "visually-hidden" }, options.caption), h("thead", {}, headRow), tbody);

  function sorted(): T[] {
    const column = columns.find((c) => c.key === sort.key);
    if (!column?.sortValue || options.onSort) return rows;
    const value = column.sortValue;
    return [...rows].sort((a, b) => {
      const x = value(a);
      const y = value(b);
      const order = x < y ? -1 : x > y ? 1 : 0;
      return sort.descending ? -order : order;
    });
  }

  function renderHead(): void {
    headRow.replaceChildren(
      ...columns.map((c) => {
        const active = sort.key === c.key;
        const ariaSort = active ? (sort.descending ? "descending" : "ascending") : "none";
        const th = h("th", { scope: "col", class: c.numeric ? "num" : "", "aria-sort": c.sortValue ? ariaSort : undefined });
        if (c.sortValue) {
          th.append(
            h(
              "button",
              {
                type: "button",
                class: "sort",
                onclick: () => {
                  sort = { key: c.key, descending: active ? !sort.descending : c.numeric === true };
                  options.onSort?.(sort.key, sort.descending);
                  renderHead();
                  renderBody();
                },
              },
              c.label,
              h("span", { "aria-hidden": "true", class: "sort-mark" }, active ? (sort.descending ? " ↓" : " ↑") : ""),
            ),
          );
        } else {
          th.textContent = c.label;
        }
        return th;
      }),
    );
  }

  function renderBody(): void {
    tbody.replaceChildren(
      ...sorted().map((row, index) => {
        const tr = h("tr", {
          tabindex: options.onOpen ? (index === 0 ? 0 : -1) : undefined,
          class: options.onOpen ? "clickable" : "",
        });
        for (const c of columns) tr.append(h("td", { class: c.numeric ? "num" : "" }, c.render(row)));
        if (options.onOpen) {
          tr.addEventListener("click", () => options.onOpen?.(row));
          tr.addEventListener("keydown", (event) => {
            const target = event.currentTarget as HTMLTableRowElement;
            if (event.key === "Enter") options.onOpen?.(row);
            const next = event.key === "ArrowDown" ? target.nextElementSibling : event.key === "ArrowUp" ? target.previousElementSibling : null;
            if (next instanceof HTMLTableRowElement) {
              event.preventDefault();
              target.tabIndex = -1;
              next.tabIndex = 0;
              next.focus();
            }
          });
        }
        return tr;
      }),
    );
  }

  renderHead();
  renderBody();
  return h("div", { class: "table-wrap" }, table);
}
