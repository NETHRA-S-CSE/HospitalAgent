import { Compass, Home } from "lucide-react";
import { Link } from "react-router-dom";
import { EmptyState } from "@/components/common/EmptyState";
import { Button } from "@/components/ui/button";

export function NotFoundPage() {
  return (
    <div className="py-12">
      <EmptyState
        icon={Compass}
        title="404 — Page Not Found"
        description="The requested HospitalAgent route does not exist. Use the sidebar or return to the Command Center."
        action={
          <Link to="/">
            <Button variant="default" size="sm">
              <Home className="h-4 w-4" aria-hidden="true" />
              Go to Command Center
            </Button>
          </Link>
        }
      />
    </div>
  );
}
