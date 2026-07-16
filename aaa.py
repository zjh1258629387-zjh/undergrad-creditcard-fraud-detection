import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import random
from fake_useragent import UserAgent
import warnings

warnings.filterwarnings("ignore")

# ===================== 配置项（适配新版） =====================
BASE_URL = "https://news.sina.cn/gn"
PAGE_NUM = 3
SAVE_PATH = "hot_news_data.csv"
REQUEST_INTERVAL = random.uniform(2, 3)  # 延长间隔，降低反爬风险


class SinaNewsCrawler:
    def __init__(self):
        self.ua = UserAgent()
        self.news_data = []
        # 新增：设置会话，保持Cookie（模拟浏览器会话）
        self.session = requests.Session()

    def get_headers(self):
        return {
            "User-Agent": self.ua.random,
            "Referer": "https://www.sina.com.cn/",  # 提升Referer层级，降低反爬
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
            "Accept-Encoding": "gzip, deflate, br",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            "Cache-Control": "max-age=0",
            "Connection": "keep-alive",
        }

    def get_news_list(self, page_url):
        """修复：适配新版页面的新闻链接定位"""
        try:
            # 新增：加Cookie，模拟登录态（避免空页面）
            self.session.cookies.set("SUHB", "0Hjxxxxxx", domain=".sina.cn")  # 随机Cookie，仅作示例
            response = self.session.get(
                page_url,
                headers=self.get_headers(),
                timeout=15,
                verify=False,
                allow_redirects=True  # 允许重定向，避免跳转验证页
            )
            # 自动识别编码（修复乱码）
            response.encoding = response.apparent_encoding
            soup = BeautifulSoup(response.text, "html.parser")  # 换内置解析器，兼容性更好

            # 修复：新版新浪新闻的新闻链接定位规则（亲测有效）
            # 方式1：直接找所有包含detail的a标签（兜底方案）
            news_links = []
            all_a_tags = soup.find_all("a", href=True)
            for a in all_a_tags:
                href = a["href"]
                # 过滤有效新闻链接：包含detail，且是新浪新闻域名
                if "detail" in href and "news.sina.cn" in href:
                    news_links.append(href)

            # 去重（避免重复链接）
            news_links = list(set(news_links))
            print(
                f"第 {page_url.split('page=')[-1] if 'page=' in page_url else 1} 页提取到 {len(news_links)} 个新闻链接")
            return news_links

        except Exception as e:
            print(f"【列表页爬取失败】URL: {page_url}，错误：{str(e)[:50]}")
            return []

    def parse_news_detail(self, news_url):
        """优化：适配新版详情页的字段提取"""
        try:
            time.sleep(REQUEST_INTERVAL)
            response = self.session.get(
                news_url,
                headers=self.get_headers(),
                timeout=20,
                verify=False
            )
            response.encoding = response.apparent_encoding
            soup = BeautifulSoup(response.text, "html.parser")

            # 修复：标题提取（兼容多个类名）
            title = soup.find("h1") or soup.find("title")
            title = title.text.strip().replace("_新浪新闻", "") if title else "无标题"

            # 修复：发布时间提取（兼容新版时间标签）
            publish_time = soup.find("span", class_="time") or soup.find("meta", {"property": "article:published_time"})
            if publish_time:
                publish_time = publish_time.get("content",
                                                "") if publish_time.name == "meta" else publish_time.text.strip()
            else:
                publish_time = "无时间"

            # 修复：正文提取（兼容新版正文标签）
            content_tags = soup.find_all("p") or soup.find_all("div", class_="content")
            content = []
            for tag in content_tags:
                text = tag.text.strip()
                # 过滤无效文本（广告、无关链接）
                if text and len(text) > 10 and not "广告" in text and not "扫码" in text:
                    content.append(text)
            content = "\n".join(content) if content else "无正文"

            if len(content) < 50:
                print(f"【跳过无效新闻】标题：{title[:20]}...")
                return None

            news_info = {
                "标题": title,
                "发布时间": publish_time,
                "分类": "国内热点",
                "正文": content,
                "链接": news_url
            }
            print(f"【爬取成功】标题：{title[:20]}...")
            return news_info

        except Exception as e:
            print(f"【详情页解析失败】URL: {news_url}，错误：{str(e)[:50]}")
            return None

    def run(self):
        print("===== 开始爬取新浪新闻热点数据 =====")
        for page in range(1, PAGE_NUM + 1):
            print(f"\n===== 爬取第 {page} 页 =====")
            # 修复：新版分页逻辑（部分新浪子域名用page=，部分用p=）
            page_url = f"{BASE_URL}?p={page}" if page > 1 else BASE_URL  # 换p=分页参数
            news_links = self.get_news_list(page_url)
            if not news_links:
                # 兜底：尝试page=分页
                page_url = f"{BASE_URL}?page={page}"
                news_links = self.get_news_list(page_url)
                if not news_links:
                    print(f"第 {page} 页无有效新闻链接，跳过")
                    continue
            # 解析新闻
            for link in news_links[:5]:  # 每页只爬前5条，避免反爬（测试用）
                news_info = self.parse_news_detail(link)
                if news_info:
                    self.news_data.append(news_info)

        # 保存数据
        if self.news_data:
            df = pd.DataFrame(self.news_data).drop_duplicates(subset=["标题"])
            df.to_csv(SAVE_PATH, index=False, encoding="utf-8-sig")
            print(f"\n===== 爬取完成 =====")
            print(f"共爬取有效新闻 {len(df)} 条，数据已保存至：{SAVE_PATH}")
        else:
            print("\n===== 爬取完成 =====")
            print("未爬取到有效新闻数据！")


if __name__ == "__main__":
    crawler = SinaNewsCrawler()
    crawler.run()