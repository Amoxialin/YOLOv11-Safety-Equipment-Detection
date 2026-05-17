import sqlite3
import csv
import os


def export_db_to_csv():
    db_path = "safety_logs.db"
    csv_path = "违规记录表.csv"

    if not os.path.exists(db_path):
        print(f"❌ 找不到数据库文件 {db_path}，请先运行主程序生成报警记录！")
        return

    try:
        # 连接数据库
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        # 查询所有记录
        cursor.execute("SELECT id, event_time, status, confidence, image_path FROM warning_events")
        rows = cursor.fetchall()

        # 写入 CSV 文件 (带 UTF-8-SIG 编码防止 Excel 乱码)
        with open(csv_path, mode='w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            # 写入表头
            writer.writerow(['序号', '报警时间', '违规类型', '置信度(精确度)', '抓拍图片路径'])

            # 写入数据并做简单的中文翻译
            for row in rows:
                row_list = list(row)
                # 将英文状态翻译成中文
                if row_list[2] == "NO_VEST":
                    row_list[2] = "未穿反光衣"
                elif row_list[2] == "NO_HELMET":
                    row_list[2] = "未戴安全帽"
                elif row_list[2] == "NO_HELMET_AND_NO_VEST":
                    row_list[2] = "未佩戴安全帽与反光衣"

                # 保留两位小数的置信度
                row_list[3] = f"{row_list[3]:.2f}"
                writer.writerow(row_list)

        print(f" 导出成功！共导出 {len(rows)} 条记录。")
        print(f"请在项目文件夹下找到【{csv_path}】，可以用 Excel 打开查看！")
        # print("💡 导师提示：这个表格整理一下，可以直接放进你的毕业论文第五章哦！")

    except Exception as e:
        print(f"❌ 导出出错：{e}")
    finally:
        if 'conn' in locals():
            conn.close()


if __name__ == "__main__":
    export_db_to_csv()
