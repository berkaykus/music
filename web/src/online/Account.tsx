import { useState } from "react";
import { Dialog } from "../components/ui";
import { navigate } from "../lib/router";
import { online as o, t } from "../strings";
import { useStore } from "./store";
import { getAuth, plan } from "./transport";

/** In the bar next to the settings. */
export function AccountMenu() {
  const session = useStore(getAuth().session);
  const current = useStore(plan);
  const [open, setOpen] = useState(false);
  if (!session) return null;
  return (
    <>
      <button type="button" className="button small" onClick={() => setOpen(true)}>{o.account.open}</button>
      {open && (
        <Dialog title={o.account.open} className="confirm account" onClose={() => setOpen(false)}>
          <dl>
            <dt>{o.signIn.email}</dt>
            <dd>{session.email}</dd>
            {current && (
              <>
                <dt>{o.account.plan}</dt>
                <dd>{current.label}</dd>
              </>
            )}
          </dl>
          <div className="dialog-actions">
            <button type="button" className="button" onClick={() => void getAuth().signOut()}>{o.account.signOut}</button>
            <button type="button" className="button" onClick={() => (setOpen(false), navigate("/abonelik"))}>{o.account.subscription}</button>
            <button type="button" className="button" onClick={() => setOpen(false)}>{t.export.close}</button>
          </div>
        </Dialog>
      )}
    </>
  );
}
