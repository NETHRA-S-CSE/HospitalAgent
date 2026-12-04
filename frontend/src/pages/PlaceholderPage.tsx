import { ArrowLeft } from "lucide-react";
import { Link } from "react-router-dom";
import { EmptyState } from "@/components/common/EmptyState";
import { PageHeader } from "@/components/common/PageHeader";
import { StatusBadge } from "@/components/common/StatusBadge";
import type { NavItem } from "@/components/layout/navigation";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

interface PlaceholderPageProps {
  item: NavItem;
}

export function PlaceholderPage({ item }: PlaceholderPageProps) {
  return (
    <div className="space-y-6">
      <PageHeader
        title={item.title}
        description={item.description}
        icon={item.icon}
        badges={
          <>
            <StatusBadge status="coming_soon" label="Coming Soon" />
            <StatusBadge status="prototype" label={item.milestoneHint} />
          </>
        }
        actions={
          <Link to="/">
            <Button variant="outline" size="sm">
              <ArrowLeft className="h-4 w-4" aria-hidden="true" />
              Back to Command Center
            </Button>
          </Link>
        }
      />

      <Card>
        <CardHeader>
          <CardTitle className="text-base font-semibold text-slate-900">
            Module Scope (Pending Upcoming Milestone)
          </CardTitle>
        </CardHeader>
        <CardContent>
          <EmptyState
            icon={item.icon}
            title={`${item.title} is scheduled for ${item.milestoneHint}`}
            description="This route shell is wired into HospitalAgent navigation. Interactive views and team-agreed API integrations will be enabled in upcoming milestones without changing the approved architecture."
            action={
              <Link to="/">
                <Button variant="default" size="sm">
                  Return to Command Center
                </Button>
              </Link>
            }
          />
        </CardContent>
      </Card>
    </div>
  );
}
