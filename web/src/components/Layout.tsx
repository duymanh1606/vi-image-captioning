import type { ReactNode } from "react";
import { NavLink, useSearchParams } from "react-router";

export function Layout({ children }: { children: ReactNode }) {
  const [params] = useSearchParams();
  const q = params.get("q");
  const carry = q ? `?q=${encodeURIComponent(q)}` : "";
  const tab = ({ isActive }: { isActive: boolean }) =>
    `rounded-md px-3 py-1.5 text-sm font-medium ${
      isActive ? "bg-teal-700 text-white" : "text-stone-700 hover:bg-stone-200"
    }`;
  return (
    <div className="flex min-h-screen flex-col">
      <header className="border-b border-stone-200 bg-white">
        <div className="mx-auto flex max-w-screen-2xl flex-wrap items-center justify-between gap-3 px-4 py-3">
          <NavLink to="/" className="text-lg font-bold tracking-tight text-stone-900">
            Tìm ảnh bằng câu tiếng Việt
          </NavLink>
          <nav aria-label="Màn hình" className="flex gap-1">
            <NavLink to={`/${carry}`} end className={tab}>
              Tìm kiếm
            </NavLink>
            <NavLink to={`/compare${carry}`} className={tab}>
              So sánh
            </NavLink>
          </nav>
        </div>
      </header>
      <main className="mx-auto flex w-full max-w-screen-2xl flex-1 flex-col gap-4 px-4 py-5">{children}</main>
      <footer className="border-t border-stone-200 py-3 text-center text-xs text-stone-500">
        Ảnh được tìm theo caption mà từng model sinh ra · <a className="underline" href="/docs">API</a>
      </footer>
    </div>
  );
}

export function Notice({ children, onClose }: { children: ReactNode; onClose?: () => void }) {
  return (
    <div role="status" className="flex items-start justify-between gap-3 rounded-md border border-sky-200 bg-sky-50 px-3 py-2 text-sm text-sky-900">
      <span>{children}</span>
      {onClose ? (
        <button type="button" onClick={onClose} aria-label="Ẩn thông báo" className="text-sky-700 hover:text-sky-950">
          ✕
        </button>
      ) : null}
    </div>
  );
}
