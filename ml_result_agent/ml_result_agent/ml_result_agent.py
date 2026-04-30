from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import matplotlib.pyplot as plt


class MLResultAnalysisAgent:
    """
    机器学习实验结果分析 Agent

    功能：
    1. 自动读取实验结果 CSV 文件
    2. 自动识别数据集列、方法列和数值指标列
    3. 对不同方法在不同数据集上的实验结果进行对比
    4. 自动生成汇总表、排名表和论文式分析文字
    5. 自动绘制柱状图和隐私-效用权衡图
    6. 输出 Markdown 实验分析报告
    """

    def __init__(
        self,
        input_path: str,
        output_dir: str = "outputs",
        dataset_col: Optional[str] = None,
        method_col: Optional[str] = None,
    ) -> None:
        self.input_path = Path(input_path)
        self.output_dir = Path(output_dir)
        self.dataset_col = dataset_col
        self.method_col = method_col
        self.df: Optional[pd.DataFrame] = None
        self.metric_cols: List[str] = []
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(self) -> None:
        print("========== 机器学习实验结果分析 Agent 启动 ==========")
        self.load_data()
        self.detect_columns()
        self.clean_data()
        summary_df = self.generate_summary_table()
        ranking_df = self.generate_ranking_table(summary_df)
        best_df = self.generate_best_method_table(ranking_df)
        self.save_tables(summary_df, ranking_df, best_df)
        self.generate_all_plots(summary_df)
        report_text = self.generate_report(summary_df, ranking_df, best_df)
        self.save_report(report_text)
        print("========== 分析完成 ==========")
        print(f"输出目录：{self.output_dir.resolve()}")

    def load_data(self) -> None:
        if not self.input_path.exists():
            raise FileNotFoundError(f"找不到输入文件：{self.input_path}")
        try:
            self.df = pd.read_csv(self.input_path)
        except UnicodeDecodeError:
            self.df = pd.read_csv(self.input_path, encoding="gbk")
        if self.df.empty:
            raise ValueError("CSV 文件为空，无法分析。")
        print(f"[1] 数据读取成功：{self.input_path}")
        print(f"    数据行数：{self.df.shape[0]}")
        print(f"    数据列数：{self.df.shape[1]}")
        print(f"    字段列表：{list(self.df.columns)}")

    def detect_columns(self) -> None:
        if self.df is None:
            raise ValueError("数据尚未加载。")
        columns = list(self.df.columns)
        if self.dataset_col is None:
            self.dataset_col = self._find_first_existing_col(["dataset", "data", "task", "数据集", "数据集名称"])
        if self.method_col is None:
            self.method_col = self._find_first_existing_col(["method", "model", "algorithm", "方法", "模型", "算法"])
        if self.dataset_col is None:
            self.dataset_col = "dataset"
            self.df[self.dataset_col] = "DefaultDataset"
        if self.method_col is None:
            raise ValueError(
                "无法自动识别方法列。请确保 CSV 中包含 method、model、algorithm、方法、模型 等字段之一，"
                "或者使用 --method-col 手动指定。"
            )
        non_metric_cols = {self.dataset_col, self.method_col}
        metric_cols = []
        for col in columns:
            if col in non_metric_cols:
                continue
            converted = pd.to_numeric(self.df[col], errors="coerce")
            valid_ratio = converted.notna().mean()
            if valid_ratio >= 0.6:
                metric_cols.append(col)
                self.df[col] = converted
        if not metric_cols:
            raise ValueError("未检测到可分析的数值指标列。")
        self.metric_cols = metric_cols
        print("[2] 字段识别完成")
        print(f"    数据集列：{self.dataset_col}")
        print(f"    方法列：{self.method_col}")
        print(f"    指标列：{self.metric_cols}")

    def _find_first_existing_col(self, candidates: List[str]) -> Optional[str]:
        if self.df is None:
            return None
        lower_map = {col.lower(): col for col in self.df.columns}
        for candidate in candidates:
            if candidate in self.df.columns:
                return candidate
            if candidate.lower() in lower_map:
                return lower_map[candidate.lower()]
        return None

    def clean_data(self) -> None:
        if self.df is None:
            raise ValueError("数据尚未加载。")
        self.df[self.dataset_col] = self.df[self.dataset_col].astype(str)
        self.df[self.method_col] = self.df[self.method_col].astype(str)
        before_rows = self.df.shape[0]
        self.df = self.df.dropna(subset=[self.method_col])
        after_rows = self.df.shape[0]
        if before_rows != after_rows:
            print(f"[3] 数据清洗：删除 {before_rows - after_rows} 行方法名为空的数据。")
        else:
            print("[3] 数据清洗完成：未发现方法名为空的数据。")
        for col in self.metric_cols:
            missing_count = self.df[col].isna().sum()
            if missing_count > 0:
                mean_value = self.df[col].mean()
                self.df[col] = self.df[col].fillna(mean_value)
                print(f"    指标 {col} 存在 {missing_count} 个缺失值，已使用均值 {mean_value:.6f} 填充。")

    def generate_summary_table(self) -> pd.DataFrame:
        if self.df is None:
            raise ValueError("数据尚未加载。")
        group_cols = [self.dataset_col, self.method_col]
        summary_df = self.df.groupby(group_cols, as_index=False)[self.metric_cols].mean()
        print("[4] 指标汇总表生成完成。")
        return summary_df

    def generate_ranking_table(self, summary_df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for dataset_name in sorted(summary_df[self.dataset_col].unique()):
            dataset_part = summary_df[summary_df[self.dataset_col] == dataset_name]
            for metric in self.metric_cols:
                higher_is_better = self._higher_is_better(metric)
                sorted_part = dataset_part.sort_values(by=metric, ascending=not higher_is_better)
                for rank, (_, row) in enumerate(sorted_part.iterrows(), start=1):
                    rows.append({
                        self.dataset_col: dataset_name,
                        "metric": metric,
                        self.method_col: row[self.method_col],
                        "value": row[metric],
                        "rank": rank,
                        "higher_is_better": higher_is_better,
                    })
        ranking_df = pd.DataFrame(rows)
        print("[5] 方法排名表生成完成。")
        return ranking_df

    def generate_best_method_table(self, ranking_df: pd.DataFrame) -> pd.DataFrame:
        best_df = ranking_df[ranking_df["rank"] == 1].copy()
        print("[6] 最优方法表生成完成。")
        return best_df

    def save_tables(self, summary_df: pd.DataFrame, ranking_df: pd.DataFrame, best_df: pd.DataFrame) -> None:
        summary_path = self.output_dir / "summary_table.csv"
        ranking_path = self.output_dir / "ranking_table.csv"
        best_path = self.output_dir / "best_method_table.csv"
        summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
        ranking_df.to_csv(ranking_path, index=False, encoding="utf-8-sig")
        best_df.to_csv(best_path, index=False, encoding="utf-8-sig")
        print("[7] 表格文件保存完成：")
        print(f"    {summary_path}")
        print(f"    {ranking_path}")
        print(f"    {best_path}")

    def generate_all_plots(self, summary_df: pd.DataFrame) -> None:
        plot_dir = self.output_dir / "figures"
        plot_dir.mkdir(parents=True, exist_ok=True)
        for dataset_name in sorted(summary_df[self.dataset_col].unique()):
            dataset_part = summary_df[summary_df[self.dataset_col] == dataset_name]
            for metric in self.metric_cols:
                self.plot_bar_chart(dataset_part, dataset_name, metric, plot_dir)
        self.plot_privacy_utility_tradeoff(summary_df, plot_dir)
        print("[8] 图表生成完成。")

    def plot_bar_chart(self, dataset_part: pd.DataFrame, dataset_name: str, metric: str, plot_dir: Path) -> None:
        methods = dataset_part[self.method_col].astype(str).tolist()
        values = dataset_part[metric].astype(float).tolist()
        plt.figure(figsize=(10, 6))
        plt.bar(methods, values)
        plt.xlabel("Method")
        plt.ylabel(metric)
        plt.title(f"{dataset_name} - {metric}")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        save_path = plot_dir / f"{self._safe_filename(dataset_name)}_{self._safe_filename(metric)}_bar.png"
        plt.savefig(save_path, dpi=300)
        plt.close()

    def plot_privacy_utility_tradeoff(self, summary_df: pd.DataFrame, plot_dir: Path) -> None:
        utility_col = self._find_metric_by_keywords(["test_acc", "accuracy", "acc", "f1", "auc"])
        privacy_col = self._find_metric_by_keywords(["mia_attack_acc", "attack_acc", "privacy_risk", "attack_success"])
        if utility_col is None or privacy_col is None:
            print("    未检测到适合绘制隐私-效用权衡图的指标，已跳过。")
            return
        for dataset_name in sorted(summary_df[self.dataset_col].unique()):
            dataset_part = summary_df[summary_df[self.dataset_col] == dataset_name]
            plt.figure(figsize=(8, 6))
            x_values = dataset_part[privacy_col].astype(float).tolist()
            y_values = dataset_part[utility_col].astype(float).tolist()
            method_names = dataset_part[self.method_col].astype(str).tolist()
            plt.scatter(x_values, y_values)
            for x, y, method in zip(x_values, y_values, method_names):
                plt.text(x, y, method, fontsize=9)
            plt.xlabel(privacy_col)
            plt.ylabel(utility_col)
            plt.title(f"{dataset_name} - Privacy Utility Tradeoff")
            plt.tight_layout()
            save_path = plot_dir / f"{self._safe_filename(dataset_name)}_privacy_utility_tradeoff.png"
            plt.savefig(save_path, dpi=300)
            plt.close()

    def generate_report(self, summary_df: pd.DataFrame, ranking_df: pd.DataFrame, best_df: pd.DataFrame) -> str:
        lines = []
        lines.append("# 机器学习实验结果自动分析报告")
        lines.append("")
        lines.append("## 1. 实验结果概述")
        lines.append("")
        lines.append("本报告由机器学习实验结果分析 Agent 自动生成。该 Agent 读取实验结果表格后，对不同数据集、不同方法以及多个评价指标进行了统一对比分析。")
        lines.append("")
        dataset_count = summary_df[self.dataset_col].nunique()
        method_count = summary_df[self.method_col].nunique()
        metric_count = len(self.metric_cols)
        lines.append(f"本次实验共包含 **{dataset_count}** 个数据集，**{method_count}** 种方法，**{metric_count}** 个评价指标。")
        lines.append("")
        lines.append("检测到的评价指标如下：")
        lines.append("")
        for metric in self.metric_cols:
            direction = "越大越好" if self._higher_is_better(metric) else "越小越好"
            lines.append(f"- `{metric}`：{direction}")
        lines.append("")
        lines.append("## 2. 各数据集最优方法分析")
        lines.append("")
        for dataset_name in sorted(summary_df[self.dataset_col].unique()):
            lines.append(f"### 数据集：{dataset_name}")
            lines.append("")
            dataset_best = best_df[best_df[self.dataset_col] == dataset_name]
            for _, row in dataset_best.iterrows():
                metric = row["metric"]
                method = row[self.method_col]
                value = row["value"]
                direction = "最高" if row["higher_is_better"] else "最低"
                lines.append(f"在 `{metric}` 指标上，方法 **{method}** 取得了{direction}结果，对应数值为 **{value:.6f}**。")
            lines.append("")
        lines.append("## 3. 主要指标对比分析")
        lines.append("")
        for metric in self.metric_cols:
            lines.append(f"### 指标：{metric}")
            lines.append("")
            metric_ranking = ranking_df[ranking_df["metric"] == metric]
            if self._higher_is_better(metric):
                lines.append(f"`{metric}` 属于正向指标，数值越高表示方法效果越好。")
            else:
                lines.append(f"`{metric}` 属于反向指标，数值越低表示方法效果越好。")
            lines.append("")
            for dataset_name in sorted(metric_ranking[self.dataset_col].unique()):
                part = metric_ranking[metric_ranking[self.dataset_col] == dataset_name]
                best_row = part[part["rank"] == 1].iloc[0]
                worst_row = part[part["rank"] == part["rank"].max()].iloc[0]
                diff = abs(best_row["value"] - worst_row["value"])
                lines.append(
                    f"在数据集 **{dataset_name}** 上，表现最优的方法为 **{best_row[self.method_col]}**，数值为 **{best_row['value']:.6f}**；"
                    f"表现相对较弱的方法为 **{worst_row[self.method_col]}**，数值为 **{worst_row['value']:.6f}**。"
                    f"二者差值为 **{diff:.6f}**，说明不同方法在该指标上存在一定差异。"
                )
            lines.append("")
        privacy_text = self.generate_privacy_utility_text(summary_df)
        if privacy_text:
            lines.append("## 4. 隐私-效用权衡分析")
            lines.append("")
            lines.extend(privacy_text)
            lines.append("")
        time_text = self.generate_time_analysis_text(summary_df)
        if time_text:
            lines.append("## 5. 时间成本分析")
            lines.append("")
            lines.extend(time_text)
            lines.append("")
        lines.append("## 6. 综合结论")
        lines.append("")
        lines.extend(self.generate_conclusion_text(summary_df, ranking_df))
        lines.append("")
        lines.append("## 7. 可改进方向")
        lines.append("")
        lines.append("后续实验可以从以下几个方面进一步优化：")
        lines.append("")
        lines.append("1. 增加更多数据集，以验证方法在不同任务场景下的泛化能力。")
        lines.append("2. 增加多次重复实验，并报告均值和标准差，以降低随机性的影响。")
        lines.append("3. 对关键超参数进行消融实验，分析不同模块对最终结果的贡献。")
        lines.append("4. 结合可视化结果进一步分析模型效用、隐私风险和时间成本之间的平衡关系。")
        lines.append("5. 对表现异常的方法进行单独排查，例如检查数据划分、训练轮数、学习率或攻击评估流程是否一致。")
        lines.append("")
        return "\n".join(lines)

    def generate_privacy_utility_text(self, summary_df: pd.DataFrame) -> List[str]:
        utility_col = self._find_metric_by_keywords(["test_acc", "accuracy", "acc", "f1", "auc"])
        privacy_col = self._find_metric_by_keywords(["mia_attack_acc", "attack_acc", "privacy_risk", "attack_success"])
        if utility_col is None or privacy_col is None:
            return []
        lines = []
        lines.append(f"本实验中，`{utility_col}` 可用于衡量模型效用，`{privacy_col}` 可用于衡量隐私攻击风险。一般来说，模型效用越高越好，隐私攻击成功率越低越好。")
        lines.append("")
        for dataset_name in sorted(summary_df[self.dataset_col].unique()):
            part = summary_df[summary_df[self.dataset_col] == dataset_name].copy()
            utility_best = part.sort_values(by=utility_col, ascending=False).iloc[0]
            privacy_best = part.sort_values(by=privacy_col, ascending=True).iloc[0]
            lines.append(
                f"在数据集 **{dataset_name}** 上，方法 **{utility_best[self.method_col]}** 在模型效用指标 `{utility_col}` 上表现最好，数值为 **{utility_best[utility_col]:.6f}**；"
                f"方法 **{privacy_best[self.method_col]}** 在隐私风险指标 `{privacy_col}` 上表现最好，攻击成功率为 **{privacy_best[privacy_col]:.6f}**。"
            )
            if utility_best[self.method_col] == privacy_best[self.method_col]:
                lines.append(f"这说明 **{utility_best[self.method_col]}** 在该数据集上同时兼顾了模型效用和隐私保护能力，综合表现较为稳定。")
            else:
                lines.append("这说明模型效用最优方法和隐私保护最优方法并不完全一致，实验中存在一定的隐私-效用权衡关系。在实际应用中，需要根据任务更重视准确率还是隐私安全来选择合适方法。")
            lines.append("")
        return lines

    def generate_time_analysis_text(self, summary_df: pd.DataFrame) -> List[str]:
        time_col = self._find_metric_by_keywords(["time", "train_time", "runtime", "cost", "seconds"])
        if time_col is None:
            return []
        lines = []
        lines.append(f"`{time_col}` 可以反映不同方法的计算成本。一般情况下，时间越短说明方法运行效率越高。")
        lines.append("")
        for dataset_name in sorted(summary_df[self.dataset_col].unique()):
            part = summary_df[summary_df[self.dataset_col] == dataset_name].copy()
            fastest = part.sort_values(by=time_col, ascending=True).iloc[0]
            slowest = part.sort_values(by=time_col, ascending=False).iloc[0]
            lines.append(
                f"在数据集 **{dataset_name}** 上，运行时间最短的方法为 **{fastest[self.method_col]}**，耗时 **{fastest[time_col]:.6f}**；"
                f"运行时间最长的方法为 **{slowest[self.method_col]}**，耗时 **{slowest[time_col]:.6f}**。"
            )
            if slowest[time_col] > 0:
                ratio = fastest[time_col] / slowest[time_col]
                lines.append(f"最快方法的耗时约为最慢方法的 **{ratio:.2%}**，说明不同方法之间存在明显的计算效率差异。")
            lines.append("")
        return lines

    def generate_conclusion_text(self, summary_df: pd.DataFrame, ranking_df: pd.DataFrame) -> List[str]:
        method_scores: Dict[str, float] = {method: 0.0 for method in summary_df[self.method_col].unique()}
        for _, row in ranking_df.iterrows():
            method_scores[row[self.method_col]] += 1.0 / row["rank"]
        sorted_methods = sorted(method_scores.items(), key=lambda x: x[1], reverse=True)
        best_method, best_score = sorted_methods[0]
        lines = [f"从整体排名情况来看，方法 **{best_method}** 的综合得分最高，综合排名得分为 **{best_score:.6f}**。这说明该方法在多个数据集和多个评价指标上的整体表现较为突出。"]
        if len(sorted_methods) >= 2:
            second_method, second_score = sorted_methods[1]
            lines.append(f"排名第二的方法为 **{second_method}**，综合排名得分为 **{second_score:.6f}**。如果该方法在某些指标上具有更低的时间成本或更好的隐私保护能力，也可以作为实际应用中的备选方案。")
        lines.append("总体来看，不同方法在准确率、隐私风险和运行成本方面往往存在差异。单纯追求某一个指标可能导致其他指标下降，因此在论文分析中应结合任务目标进行综合评价。")
        return lines

    def save_report(self, report_text: str) -> None:
        report_path = self.output_dir / "analysis_report.md"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_text)
        print("[9] Markdown 分析报告保存完成：")
        print(f"    {report_path}")

    def _higher_is_better(self, metric: str) -> bool:
        metric_lower = metric.lower()
        lower_is_better_keywords = ["loss", "error", "mae", "mse", "rmse", "time", "cost", "runtime", "latency", "mia_attack_acc", "attack_acc", "attack_success", "privacy_risk"]
        return not any(keyword in metric_lower for keyword in lower_is_better_keywords)

    def _find_metric_by_keywords(self, keywords: List[str]) -> Optional[str]:
        metric_lower_map = {metric.lower(): metric for metric in self.metric_cols}
        for keyword in keywords:
            keyword_lower = keyword.lower()
            for metric_lower, original_metric in metric_lower_map.items():
                if keyword_lower == metric_lower:
                    return original_metric
        for keyword in keywords:
            keyword_lower = keyword.lower()
            for metric_lower, original_metric in metric_lower_map.items():
                if keyword_lower in metric_lower:
                    return original_metric
        return None

    def _safe_filename(self, name: str) -> str:
        unsafe_chars = ['/', '\\', ':', '*', '?', '"', '<', '>', '|', ' ']
        safe_name = str(name)
        for char in unsafe_chars:
            safe_name = safe_name.replace(char, "_")
        return safe_name


def create_demo_csv(output_path: str) -> None:
    data = [
        {"dataset": "MNIST", "method": "Baseline", "test_acc": 0.9821, "mia_attack_acc": 0.7112, "train_time": 32.5},
        {"dataset": "MNIST", "method": "Hu-DMIG", "test_acc": 0.9758, "mia_attack_acc": 0.6234, "train_time": 45.2},
        {"dataset": "MNIST", "method": "DMIG+", "test_acc": 0.9804, "mia_attack_acc": 0.5817, "train_time": 51.8},
        {"dataset": "CIFAR10", "method": "Baseline", "test_acc": 0.7432, "mia_attack_acc": 0.6823, "train_time": 96.1},
        {"dataset": "CIFAR10", "method": "Hu-DMIG", "test_acc": 0.7285, "mia_attack_acc": 0.6046, "train_time": 122.7},
        {"dataset": "CIFAR10", "method": "DMIG+", "test_acc": 0.7391, "mia_attack_acc": 0.5538, "train_time": 139.3},
        {"dataset": "Purchase", "method": "Baseline", "test_acc": 0.8615, "mia_attack_acc": 0.7349, "train_time": 41.6},
        {"dataset": "Purchase", "method": "Hu-DMIG", "test_acc": 0.8502, "mia_attack_acc": 0.6418, "train_time": 58.4},
        {"dataset": "Purchase", "method": "DMIG+", "test_acc": 0.8589, "mia_attack_acc": 0.5975, "train_time": 65.7},
    ]
    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"示例 CSV 已生成：{output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="机器学习实验结果分析 Agent")
    parser.add_argument("--input", type=str, default=None, help="实验结果 CSV 文件路径")
    parser.add_argument("--output", type=str, default="outputs", help="输出目录")
    parser.add_argument("--dataset-col", type=str, default=None, help="数据集列名，例如 dataset")
    parser.add_argument("--method-col", type=str, default=None, help="方法/模型列名，例如 method 或 model")
    parser.add_argument("--create-demo", action="store_true", help="生成示例 results.csv 文件")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.create_demo:
        create_demo_csv("results.csv")
        return
    if args.input is None:
        print("请使用 --input 指定 CSV 文件路径。")
        print("例如：python ml_result_agent.py --input results.csv --output outputs")
        print("如果你想先生成示例数据，可以运行：python ml_result_agent.py --create-demo")
        return
    agent = MLResultAnalysisAgent(
        input_path=args.input,
        output_dir=args.output,
        dataset_col=args.dataset_col,
        method_col=args.method_col,
    )
    agent.run()


if __name__ == "__main__":
    main()
