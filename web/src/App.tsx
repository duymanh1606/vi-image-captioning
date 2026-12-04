import { Link, Route, Routes } from "react-router";
import { Layout } from "./components/Layout";
import { ComparePage } from "./pages/ComparePage";
import { SearchPage } from "./pages/SearchPage";

export function App() {
  return (
    <Layout>
      <Routes>
        <Route path="/" element={<SearchPage />} />
        <Route path="/compare" element={<ComparePage />} />
        <Route
          path="*"
          element={
            <p className="rounded-lg bg-white p-6 text-center">
              Không có trang này.{" "}
              <Link to="/" className="text-teal-700 underline">
                Về trang tìm kiếm
              </Link>
            </p>
          }
        />
      </Routes>
    </Layout>
  );
}
