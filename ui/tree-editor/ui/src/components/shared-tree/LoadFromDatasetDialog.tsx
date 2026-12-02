import React, { useState } from 'react';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Button } from "@/components/ui/button";
import { useToast } from "@/hooks/use-toast";
import {
  listDatasetStoresApiV1DatasetStoresGet,
  listDatasetStoreTablesApiV1DatasetStoresDatasetStoreNameTablesGet,
  getTableDetailsApiV1DatasetStoresDatasetStoreNameTablesTableNameGet
} from "@/api";
import type { DatasetStoreInfo } from "@/api/types.gen";
import type { PolarsDataType } from '../flat-rules/output-types';

type InputSchemaField = [string, PolarsDataType];

interface LoadFromDatasetDialogProps {
  open: boolean;
  onClose: () => void;
  onSchemaLoaded: (schema: InputSchemaField[]) => void;
}

export const LoadFromDatasetDialog: React.FC<LoadFromDatasetDialogProps> = ({
  open,
  onClose,
  onSchemaLoaded
}) => {
  const [datasetStores, setDatasetStores] = useState<Record<string, DatasetStoreInfo>>({});
  const [selectedDatasetStore, setSelectedDatasetStore] = useState<string>('');
  const [selectedTable, setSelectedTable] = useState<string>('');
  const [tables, setTables] = useState<string[]>([]);
  const [loading, setLoading] = useState(false);
  const [loadingTables, setLoadingTables] = useState(false);
  const { toast } = useToast();

  React.useEffect(() => {
    if (open) {
      fetchDatasetStores();
    }
  }, [open]);

  React.useEffect(() => {
    if (selectedDatasetStore) {
      fetchTables(selectedDatasetStore);
    }
  }, [selectedDatasetStore]);

  const fetchDatasetStores = async () => {
    try {
      const response = await listDatasetStoresApiV1DatasetStoresGet();
      if (response.data) {
        const datasetStoreRecord: Record<string, DatasetStoreInfo> = {};
        response.data.dataset_stores.forEach(ds => {
          datasetStoreRecord[ds.name] = ds;
        });
        setDatasetStores(datasetStoreRecord);
      }
    } catch (error) {
      console.error('Failed to fetch dataset stores:', error);
      toast({
        title: "Error",
        description: "Failed to load dataset stores",
        variant: "destructive"
      });
    }
  };

  const fetchTables = async (datasetStoreName: string) => {
    try {
      setLoadingTables(true);
      const response = await listDatasetStoreTablesApiV1DatasetStoresDatasetStoreNameTablesGet({
        path: { dataset_store_name: datasetStoreName },
        query: { page: 1, page_size: 1000 }
      });

      if (response.data) {
        setTables(response.data.tables || []);
      }
    } catch (error) {
      console.error('Failed to fetch tables:', error);
      toast({
        title: "Error",
        description: "Failed to load tables",
        variant: "destructive"
      });
      setTables([]);
    } finally {
      setLoadingTables(false);
    }
  };

  const handleLoadSchema = async () => {
    if (!selectedDatasetStore || !selectedTable) {
      toast({
        title: "Error",
        description: "Please select both dataset store and table",
        variant: "destructive"
      });
      return;
    }

    try {
      setLoading(true);
      const response = await getTableDetailsApiV1DatasetStoresDatasetStoreNameTablesTableNameGet({
        path: {
          dataset_store_name: selectedDatasetStore,
          table_name: selectedTable
        }
      });

      if (response.data) {
        // table_schema can be either an array of tuples or an object
        let schema: InputSchemaField[];

        if (Array.isArray(response.data.table_schema)) {
          // Already in the correct format: [["field1", "Type1"], ["field2", "Type2"]]
          schema = response.data.table_schema as InputSchemaField[];
        } else {
          // Object format: {"field1": "Type1", "field2": "Type2"}
          schema = Object.entries(response.data.table_schema).map(
            ([name, type]) => [name, type as PolarsDataType]
          );
        }

        onSchemaLoaded(schema);
        onClose();
      }
    } catch (error: any) {
      console.error('Failed to load schema:', error);
      toast({
        title: "Error",
        description: error.message || "Failed to load schema from table",
        variant: "destructive"
      });
    } finally {
      setLoading(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={onClose}>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Load Schema from Dataset</DialogTitle>
          <DialogDescription>
            Select a dataset store and table to load its schema as input fields
          </DialogDescription>
        </DialogHeader>

        <div className="space-y-4 py-4">
          <div className="space-y-2">
            <label className="text-sm font-medium">Dataset Store</label>
            <Select value={selectedDatasetStore} onValueChange={setSelectedDatasetStore}>
              <SelectTrigger>
                <SelectValue placeholder="Select dataset store" />
              </SelectTrigger>
              <SelectContent>
                {Object.entries(datasetStores).map(([name, ds]) => (
                  <SelectItem key={name} value={name}>
                    {ds.display_name}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>

          <div className="space-y-2">
            <label className="text-sm font-medium">Table</label>
            <Select
              value={selectedTable}
              onValueChange={setSelectedTable}
              disabled={!selectedDatasetStore || loadingTables}
            >
              <SelectTrigger>
                <SelectValue placeholder={loadingTables ? "Loading tables..." : "Select table"} />
              </SelectTrigger>
              <SelectContent>
                {tables.map((table) => (
                  <SelectItem key={table} value={table}>
                    {table}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        </div>

        <DialogFooter>
          <Button variant="outline" onClick={onClose}>
            Cancel
          </Button>
          <Button onClick={handleLoadSchema} disabled={loading || !selectedTable}>
            {loading ? "Loading..." : "Load Schema"}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
};
