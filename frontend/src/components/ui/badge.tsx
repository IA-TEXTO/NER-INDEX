import type { HTMLAttributes } from "react";
import { cn } from "../../lib/utils";

export function Badge({
  className,
  variant = "default",
  ...props
}: HTMLAttributes<HTMLSpanElement> & { variant?: "default" | "success" | "warning" | "muted" | "purple" }) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-[11px] font-semibold tracking-wide",
        variant === "default" && "bg-primary/15 text-indigo-300",
        variant === "success" && "bg-emerald-400/10 text-emerald-300",
        variant === "warning" && "bg-amber-400/10 text-amber-300",
        variant === "muted" && "bg-muted text-muted-foreground",
        variant === "purple" && "bg-violet-400/10 text-violet-300",
        className,
      )}
      {...props}
    />
  );
}
