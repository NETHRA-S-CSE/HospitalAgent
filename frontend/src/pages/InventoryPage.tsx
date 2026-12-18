import { useMemo, useState } from "react";
import { AlertTriangle, Boxes, CheckCircle2, Package } from "lucide-react";
import { LiveForecastPanel } from "@/components/forecasts/LiveForecastPanel";
import { DataTable, type TableColumn } from "@/components/common/DataTable";
import { KpiCard } from "@/components/common/KpiCard";
import { ResourceFilterBar } from "@/components/common/ResourceFilterBar";
import { ResourcePageShell } from "@/components/common/ResourcePageShell";
import { StatusBadge } from "@/components/common/StatusBadge";
import { useInventory } from "@/hooks/useResources";
import { formatLabel } from "@/lib/resourceUtils";
import type { InventoryRecord } from "@/types/hospital";

const STOCK_STATUS_OPTIONS = [
  { value: "low_stock", label: "Low Stock (At/Below Threshold)" },
  { value: "healthy", label: "In Stock (Above Threshold)" },
];

export function InventoryPage() {
  const { data: items = [], isLoading, isFetching, error, refetch } = useInventory();
  const [search, setSearch] = useState("");
  const [categoryFilter, setCategoryFilter] = useState("ALL");
  const [stockFilter, setStockFilter] = useState("ALL");

  const categoryOptions = useMemo(() => {
    const categories = Array.from(new Set(items.map((item) => item.category))).sort();
    return categories.map((category) => ({
      value: category,
      label: formatLabel(category),
    }));
  }, [items]);

  const metrics = useMemo(() => {
    const totalItems = items.length;
    const lowStockCount = items.filter((item) => item.is_low_stock).length;
    const healthyCount = totalItems - lowStockCount;
    const totalUnits = items.reduce((sum, item) => sum + item.quantity, 0);
    return { totalItems, lowStockCount, healthyCount, totalUnits };
  }, [items]);

  const filteredItems = useMemo(() => {
    const query = search.trim().toLowerCase();
    return items.filter((item) => {
      const matchesSearch =
        !query ||
        item.name.toLowerCase().includes(query) ||
        item.sku.toLowerCase().includes(query);
      const matchesCategory = categoryFilter === "ALL" || item.category === categoryFilter;
      const matchesStock =
        stockFilter === "ALL" ||
        (stockFilter === "low_stock" && item.is_low_stock) ||
        (stockFilter === "healthy" && !item.is_low_stock);
      return matchesSearch && matchesCategory && matchesStock;
    });
  }, [items, search, categoryFilter, stockFilter]);

  const resetFilters = () => {
    setSearch("");
    setCategoryFilter("ALL");
    setStockFilter("ALL");
  };

  const columns: Array<TableColumn<InventoryRecord>> = [
    {
      key: "sku",
      header: "SKU",
      render: (item) => <span className="font-semibold text-slate-900">{item.sku}</span>,
    },
    {
      key: "name",
      header: "Item Name",
      render: (item) => <span>{item.name}</span>,
    },
    {
      key: "category",
      header: "Category",
      render: (item) => <span>{formatLabel(item.category)}</span>,
    },
    {
      key: "quantity",
      header: "Available Stock",
      render: (item) => (
        <span className={item.is_low_stock ? "font-semibold text-rose-700" : "font-medium"}>
          {item.quantity} {item.unit}
        </span>
      ),
    },
    {
      key: "reorder_threshold",
      header: "Reorder Threshold",
      render: (item) => (
        <span className="text-slate-600">
          {item.reorder_threshold} {item.unit}
        </span>
      ),
    },
    {
      key: "stock_status",
      header: "Stock Status",
      render: (item) =>
        item.is_low_stock ? (
          <StatusBadge status="critical" label="Low Stock" />
        ) : (
          <StatusBadge status="healthy" label="In Stock" />
        ),
    },
  ];

  return (
    <ResourcePageShell
      title="Inventory"
      description="Read-only medical supply stock levels, reorder thresholds, and low-stock alert indicators."
      icon={Package}
      isLoading={isLoading}
      isFetching={isFetching}
      error={error}
      onRefresh={() => void refetch()}
      loadingLabel="Loading medical inventory"
    >
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard
          title="Total Supply Items"
          value={metrics.totalItems}
          subtitle="Tracked supply SKUs"
          icon={Package}
          tone="blue"
        />
        <KpiCard
          title="Low-Stock Alerts"
          value={metrics.lowStockCount}
          subtitle="At or below reorder threshold"
          icon={AlertTriangle}
          tone={metrics.lowStockCount > 0 ? "red" : "green"}
        />
        <KpiCard
          title="Healthy Stock Items"
          value={metrics.healthyCount}
          subtitle="Above reorder threshold"
          icon={CheckCircle2}
          tone="green"
        />
        <KpiCard
          title="Total Units on Hand"
          value={metrics.totalUnits}
          subtitle="Sum across tracked units"
          icon={Boxes}
          tone="slate"
        />
      </div>

      <ResourceFilterBar
        searchLabel="Search Item Name or SKU"
        searchValue={search}
        onSearchChange={setSearch}
        searchPlaceholder="e.g. Masks or SUP-MSK-002"
        filters={[
          {
            id: "category",
            label: "Category",
            value: categoryFilter,
            onChange: setCategoryFilter,
            options: categoryOptions,
            allLabel: "All Categories",
          },
          {
            id: "stock",
            label: "Stock Status",
            value: stockFilter,
            onChange: setStockFilter,
            options: STOCK_STATUS_OPTIONS,
            allLabel: "All Stock Levels",
          },
        ]}
        totalCount={items.length}
        filteredCount={filteredItems.length}
        onReset={resetFilters}
      />

      <DataTable
        ariaLabel="Medical inventory table"
        rows={filteredItems}
        columns={columns}
        getRowKey={(item) => item.id}
        getRowClassName={(item) => (item.is_low_stock ? "bg-rose-50/40" : "")}
        emptyTitle="No matching inventory items found"
        emptyDescription="Adjust your search or filters, or verify that synthetic inventory data has been seeded."
      />

      <LiveForecastPanel
        domain="inventory"
        skus={items.length > 0 ? items.map((item) => item.sku) : undefined}
      />
    </ResourcePageShell>
  );
}
