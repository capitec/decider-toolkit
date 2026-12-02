import React, { useState } from 'react';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { Loader2 } from "lucide-react";
import { saveQueryApiV1DatasetStoresDatasetStoreNameQueriesTableNamePut } from "@/api";

interface QueryDialogProps {
  datasetStoreName: string;
  onClose: () => void;
  onSaved: () => void;
}

export const QueryDialog: React.FC<QueryDialogProps> = ({ datasetStoreName, onClose, onSaved }) => {
  const [name, setName] = useState('');
  const [sql, setSql] = useState('');
  const [rowLimit, setRowLimit] = useState(1000);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const save = async () => {
    setSaving(true);
    setError(null);
    const result = await saveQueryApiV1DatasetStoresDatasetStoreNameQueriesTableNamePut({
      path: { dataset_store_name: datasetStoreName, table_name: name.trim() },
      body: { sql, row_limit: rowLimit },
    });
    setSaving(false);
    if (result.error) {
      const detail = (result.error as { detail?: unknown }).detail;
      setError(typeof detail === 'string' ? detail : 'Failed to save the query');
      return;
    }
    onSaved();
    onClose();
  };

  return (
    <Dialog open onOpenChange={onClose}>
      <DialogContent className="max-w-2xl">
        <DialogHeader>
          <DialogTitle>New query</DialogTitle>
          <DialogDescription>
            A saved query appears as a table in {datasetStoreName}. It runs as a single SELECT and never returns more than the row limit.
          </DialogDescription>
        </DialogHeader>
        <div className="space-y-4">
          <Input placeholder="Table name" value={name} onChange={(e) => setName(e.target.value)} />
          <Textarea
            className="font-mono min-h-[200px]"
            placeholder="SELECT ..."
            value={sql}
            onChange={(e) => setSql(e.target.value)}
          />
          <div className="flex items-center space-x-2">
            <span className="text-sm">Row limit</span>
            <Input
              type="number"
              min={1}
              className="w-40"
              value={rowLimit}
              onChange={(e) => setRowLimit(Number(e.target.value))}
            />
          </div>
          {error && <div className="text-sm text-red-600">{error}</div>}
        </div>
        <DialogFooter>
          <Button variant="outline" onClick={onClose} disabled={saving}>Cancel</Button>
          <Button onClick={save} disabled={saving || !name.trim() || !sql.trim() || rowLimit < 1}>
            {saving && <Loader2 className="w-4 h-4 mr-2 animate-spin" />}
            Save
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
};
